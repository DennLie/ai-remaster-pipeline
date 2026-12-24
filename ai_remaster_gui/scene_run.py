"""Background work for single scenes: find them, restore the ones that differ, put them into the film.

    python -m ai_remaster_gui.scene_run find
    python -m ai_remaster_gui.scene_run try  --plan <file>   restore the scenes only
    python -m ai_remaster_gui.scene_run film --plan <file>   and write the film with them
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import scene_settings, source_frames, stage_plan
from .commercial_policy import stage_issue
from .config import ROOT, SCRIPTS
from .media import ensure_source_section_clip, pipeline_source_text
from .models import STAGES
from .paths import rel, resolve

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from common import find_ffmpeg, write_signature  # noqa: E402
from scene_insert import Scene, cut, insert, require_length  # noqa: E402
from stream_copy import count_video_packets, stream_format  # noqa: E402

TITLES = {stage.key: stage.title for stage in STAGES}
AT_ONCE = 4
# A step needs up to 2.6 GB for a scene in Full HD, so large pictures leave room for fewer scenes at once.
PIXELS_AT_ONCE = 4_500_000
GIVE_UP = 3  # scenes that failed: what stops three of them stops the others too


def say(text: str) -> None:
    print(f"{text}\n", end="", flush=True)  # in one piece: several scenes speak at once


# ------------------------------------------------------------------------------ find the scenes


def find(app: Any) -> None:
    import cv2
    import generate_references as shots
    from motion_clean import side_by_side
    from scene_condition import Survey

    film = resolve(pipeline_source_text(app.settings))
    capture = cv2.VideoCapture(str(film))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 24.0)
    expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    survey = Survey()

    def pictures():
        count = 0
        while True:
            ok, picture = capture.read()
            if not ok:
                return
            survey.see(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
            yield picture, count, fps
            count += 1
            if count % 100 == 0:
                say(f"Finding scenes: {min(99, int(100 * count / max(1, expected)))}%")

    samples = list(side_by_side(shots.analyze_frame, pictures()))
    looks = survey.close()
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if not samples:
        raise RuntimeError(f"The film could not be read: {film}")
    # A long shot is one scene here. Only the coloured stills need further anchors inside it.
    options = shots.build_parser().parse_args(["--source-video", str(film), "--anchor-threshold", "0"])
    found = shots.detect_shots(samples, shots.VideoInfo(width, height, fps, len(samples), len(samples) / fps), options)
    lost = scene_settings.store_found(app.settings, len(samples), fps, [shot.start_frame for shot in found], looks)
    say(f"Found {len(found)} scenes.")
    if lost:
        say(f"{lost} scene(s) with settings of their own begin or end elsewhere now; they follow the film again.")


# ------------------------------------------------------------------------------ restore one scene


def _alone(app: Any, step: str, values: dict[str, str], source: Path) -> Any:
    """ARP as if this scene were a whole film, with this one step switched on."""
    alone = copy.copy(app)
    alone.settings = copy.deepcopy(app.settings)
    alone.queue_running = True  # no step falls back to the film as it was chosen
    overall = alone.settings["global"]
    for name in ("pipeline_order", "video_order", "preprocessing_order"):
        overall.pop(name, None)
    overall.update({key: "false" for key in (*stage_plan.VIDEO_STAGES, "expand_outpaint", "colorize", "add_soundtrack", "upscale")})
    overall.update({step: "true", "source": str(source), "source_images": "", "section_start": "0", "section_end": "", source_frames.SETTING: source_frames.AS_IS})
    alone.settings[step] = dict(values)
    return alone


def _forget(result: Path, step: str, source: Path) -> None:
    """Remove what the step left beside its result; the scene itself has been moved away."""
    if result.name == "repaired.mkv":
        for report in result.parent.parent.glob("*/report.json"):
            try:
                made_from = json.loads(report.read_text(encoding="utf-8"))["identity"]["source"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if Path(made_from) == source.resolve():
                shutil.rmtree(report.parent, ignore_errors=True)
        return
    for left in result.parent.glob(f"{result.stem}*"):
        if left.is_dir():
            shutil.rmtree(left, ignore_errors=True)
        else:
            left.unlink(missing_ok=True)


def _run_step(app: Any, step: str, values: dict[str, str], source: Path, target: Path) -> None:
    from .server import current_config

    alone = _alone(app, step, values, source)
    if problem := stage_issue(alone.settings, step):
        raise RuntimeError(problem)
    by_hand = step == "dust" and alone.dust_by_hand()
    commands = [alone._dust_command(current_config(), values, kind) for kind in ("mask", "repair")] if by_hand else [alone.command_for(step)]
    result = resolve(alone.expected_outputs(step)[0])
    try:
        for command in commands:
            if subprocess.run(command, cwd=ROOT).returncode:
                raise RuntimeError(f"{TITLES[step]} failed for this scene.")
        shutil.move(result, target)
    finally:
        _forget(result, step, source)


def restore(app: Any, content: dict[str, Any], scene: dict[str, Any], place: str) -> Path:
    """The restored scene; it is computed only if this has not been done before in the same way."""
    ffmpeg = find_ffmpeg()
    result = scene_settings.result_of(content, scene)
    if result.is_file():
        say(f"{place}: already restored")
        return result
    film = resolve(scene["input"])
    if not film.is_file():
        raise RuntimeError(f"The film for this scene is missing: {rel(film)}")
    span = Scene(scene["start"], scene["end"], result)
    result.parent.mkdir(parents=True, exist_ok=True)
    scene_settings.WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scene_", dir=scene_settings.WORK) as folder_text:
        folder = Path(folder_text)
        # The steps name their results after the film they are given, so every scene needs a name of its own.
        current = folder / f"scene{result.stem}_0.mkv"
        say(f"{place}: cutting it out of the film")
        cut(ffmpeg, film, span.start, span.end, current)
        for number, (step, values) in enumerate(scene["steps"], 1):
            say(f"{place}: {TITLES[step]}")
            made = folder / f"scene{result.stem}_{number}.mkv"
            _run_step(app, step, values, current, made)
            require_length(ffmpeg, made, span)
            current = made
        shutil.move(current, result)
    return result


def _uses_graphics_card(scene: dict[str, Any]) -> bool:
    return any(
        values.get("method") in ("nafnet", "restormer") or "true" in (values.get("dearchive"), values.get("ai_descratch"))
        for _step, values in scene["steps"]
    )


def _at_once(scenes: list[dict[str, Any]]) -> int:
    """How many scenes are computed at the same time.

    Each starts programs of its own, which costs a short scene in a small picture more than its pictures.
    """
    if any(map(_uses_graphics_card, scenes)):
        return 1
    films = {resolve(scene["input"]) for scene in scenes}
    pixels = max((int(size[2]) * int(size[3]) for size in (stream_format(find_ffmpeg(), film) for film in films if film.is_file())), default=1)
    return max(1, min(AT_ONCE, os.cpu_count() or 1, PIXELS_AT_ONCE // max(1, pixels)))


def _restore_all(app: Any, content: dict[str, Any]) -> list[Scene]:
    scenes = content["scenes"]
    total = len(scenes)
    done = itertools.count(1)
    failed: list[tuple[int, BaseException]] = []
    say(f"Scenes done: 0 of {total}")

    def one(number: int) -> Scene | None:
        if len(failed) >= GIVE_UP:
            return None
        scene = scenes[number]
        try:
            restored = restore(app, content, scene, f"Scene {number + 1} of {total}")
        except Exception as exc:
            failed.append((number, exc))
            say(f"Scene {number + 1} of {total}: {exc}")
            return None
        say(f"Scenes done: {next(done)} of {total}")
        return Scene(scene["start"], scene["end"], restored)

    with ThreadPoolExecutor(max_workers=_at_once(scenes)) as pool:
        running = [pool.submit(one, number) for number in range(total)]
    if failed:
        known = scene_settings.load(app.settings)
        starts = known.starts if known else []
        numbers = sorted({starts.index(start) + 1 if (start := scenes[number]["start"]) in starts else number + 1 for number, _ in failed})
        say(f"Scenes that could not be restored: {', '.join(map(str, numbers))}. All others are kept.")
        raise RuntimeError(f"{failed[0][1]} Set these scenes differently, or like the film, and start again.")
    return [future.result() for future in running]


def run(app: Any, content: dict[str, Any], whole_film: bool) -> None:
    ffmpeg = find_ffmpeg()
    film, output = resolve(content["film"]), resolve(content["output"])
    if whole_film:
        if not film.is_file():
            raise RuntimeError("Restore the whole film first, then its single scenes.")
        frames = count_video_packets(ffmpeg, film)
        if frames != content["frames"]:
            raise RuntimeError(f"The film has {frames} pictures, but its scenes were found in {content['frames']}. Find the scenes again.")
    scenes = _restore_all(app, content)
    total = len(scenes)
    if not whole_film:
        say(f"Restored {total} scene(s).")
        return
    say("Putting the scenes into the film")
    exchanged = insert(
        ffmpeg, film, scenes, output, content["profile"], output.parent / "work", lambda percent: say(f"Putting the scenes into the film: {percent}%"),
    )
    write_signature(output, {"version": scene_settings.VERSION, "tool": "scene_run.py", **content, "exchanged": exchanged})
    kept = {scene.video.resolve() for scene in scenes}
    for old in (output.parent / "scenes").glob("*.mkv"):
        if old.resolve() not in kept:
            old.unlink(missing_ok=True)
    say(f"Wrote the film with {total} changed scene(s): {output}")


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", choices=("find", "try", "film"))
    parser.add_argument("--plan", type=Path)
    options = parser.parse_args(arguments)
    from .server import APP

    try:
        ensure_source_section_clip(APP.settings, progress=lambda percent, label: say(f"{label}: {percent}%"))
        if options.work == "find":
            find(APP)
        else:
            run(APP, json.loads(options.plan.read_text(encoding="utf-8")), options.work == "film")
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        say(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
