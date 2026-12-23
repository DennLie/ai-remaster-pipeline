"""Background work for single scenes: find them, restore the ones that differ, put them into the film.

    python -m ai_remaster_gui.scene_run find
    python -m ai_remaster_gui.scene_run try  --plan <file>   restore the scenes only
    python -m ai_remaster_gui.scene_run film --plan <file>   and write the film with them
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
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
from stream_copy import count_video_packets  # noqa: E402

TITLES = {stage.key: stage.title for stage in STAGES}


def say(text: str) -> None:
    print(text, flush=True)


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
    if step == "dust":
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
    commands = [alone._dust_command(current_config(), values, kind) for kind in ("mask", "repair")] if step == "dust" else [alone.command_for(step)]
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


def run(app: Any, content: dict[str, Any], whole_film: bool) -> None:
    ffmpeg = find_ffmpeg()
    film, output = resolve(content["film"]), resolve(content["output"])
    if whole_film:
        if not film.is_file():
            raise RuntimeError("Restore the whole film first, then its single scenes.")
        frames = count_video_packets(ffmpeg, film)
        if frames != content["frames"]:
            raise RuntimeError(f"The film has {frames} pictures, but its scenes were found in {content['frames']}. Find the scenes again.")
    scenes = []
    total = len(content["scenes"])
    for number, scene in enumerate(content["scenes"], 1):
        scenes.append(Scene(scene["start"], scene["end"], restore(app, content, scene, f"Scene {number} of {total}")))
    if not whole_film:
        say(f"Restored {total} scene(s).")
        return
    say("Putting the scenes into the film")
    exchanged = insert(ffmpeg, film, scenes, output, content["profile"], output.parent / "work")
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
