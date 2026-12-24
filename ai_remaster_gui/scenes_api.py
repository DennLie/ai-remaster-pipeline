"""What the page "Single Scenes" asks for and changes."""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import scene_advice, scene_settings
from .config import ROOT
from .manifests import read_manifest
from .media import extract_video_frame_at_frame, pipeline_source_text
from .models import STAGES
from .paths import rel, resolve, resolve_video_source

PICTURES = ROOT / ".cache" / "scenes" / "pictures"
MOST_PICTURES = 60  # in one answer

TITLES = {**{stage.key: stage.title for stage in STAGES}, "detail": "Detail Enhancement (legacy)"}
SHOT_SEARCH = {"sample_seconds": 0.0, "shot_threshold": 0.075, "min_shot_seconds": 1.0}  # as the search for scenes does it
LONG_SCENE = 8.0        # seconds after which Shot Detection may divide a scene (--anchor-min-seconds)


def _output(settings: scene_settings.Settings, step: str, source: str) -> str:
    from .server import ordered_video_output

    return ordered_video_output(settings, step, source)


def _trial(app: Any, starts: list[int]) -> dict[str, Any]:
    """The plan for some scenes alone. It begins with the newest finished film, or with the film as it was chosen."""
    return scene_settings.plan(app.settings, _output, only=starts, ready=app.stage_is_current)


def state(app: Any) -> dict[str, Any]:
    settings = app.settings
    scenes = scene_settings.load(settings)
    film = dict(scene_settings.film_steps(settings))
    steps = [
        {
            "key": key, "title": TITLES[key], "on": key in film, "values": scene_settings.values_of(settings, key),
            "fields": scene_settings.fields(key), "shown_with": scene_settings.SHOWN_WITH.get(key, {}),
        }
        for key in scene_settings.steps_in_order(settings)
        # The older sharpening step is offered only where it is in use.
        if key != "detail" or key in film or scenes and any(key in chosen for chosen in scenes.settings.values())
    ]
    source = pipeline_source_text(settings)
    answer: dict[str, Any] = {"source": source, "steps": steps, "starts": [], "frames": 0, "fps": 24.0, "settings": {}, "changed": [], "tried": {}, "film": "", "condition": None}
    if scenes is None:
        return answer
    changed = scene_settings.changed(settings)
    trial = _trial(app, changed)
    tried = {row["start"]: scene_settings.result_of(trial, row) for row in trial["scenes"]}
    film_ready = all(app.stage_is_current(key) for key in film) and resolve(trial["film"]).is_file()
    return {
        **answer, "starts": scenes.starts, "frames": scenes.frames, "fps": scenes.fps, "changed": changed,
        "settings": {start: {step: {key: value for key, value in choice.items() if key != scene_settings.SUGGESTED} for step, choice in steps.items()} for start, steps in scenes.settings.items()},
        "condition": scene_advice.state(settings, scenes, TITLES),
        "tried": {start: rel(path) for start, path in tried.items() if path.is_file()},
        "film": trial["film"] if film and film_ready else "",
    }


def cuts_for_shots(settings: scene_settings.Settings) -> str:
    """The list of scenes that Shot Detection takes over, or "" if it searches for itself: without such a list, with search settings of its own, or to make everything again."""
    values = settings.get("shots", {})
    if scene_settings.load(settings) is None or "true" in (values.get("force"), values.get("dry_run")) or values.get("compute") == "runpod":
        return ""
    try:
        if any(float(values.get(name) or usual) != usual for name, usual in SHOT_SEARCH.items()):
            return ""
    except ValueError:
        return ""
    return rel(scene_settings.file_for(settings))


def shots_state(settings: scene_settings.Settings, shot_list: str) -> dict[str, Any]:
    """How the shots of the film agree with its single scenes.

    Shot Detection divides a long scene where its picture has changed. A cut that follows sooner is a difference."""
    scenes = scene_settings.load(settings)
    if scenes is None:
        return {}
    rows = read_manifest(resolve(shot_list)) if shot_list else []
    try:
        starts, end = sorted(int(row["start_frame"]) for row in rows), int(rows[-1]["end_frame"]) if rows else scenes.frames
    except (KeyError, TypeError, ValueError):
        return {}
    if abs(end - scenes.frames) > 1:
        return {}
    known = set(scenes.starts)
    more = [start - before for before, start in zip(starts, starts[1:]) if start not in known]
    different = len(known - set(starts)) + sum(length < LONG_SCENE * scenes.fps for length in more) if rows else 0
    return {"scenes": len(known), "taken": bool(cuts_for_shots(settings)), "found": bool(rows), "different": different, "divided": bool(more)}


def pictures(app: Any, starts: list[int]) -> dict[int, str]:
    """A still from the middle of each of these scenes."""
    scenes = scene_settings.load(app.settings)
    source = resolve_video_source(pipeline_source_text(app.settings))
    if scenes is None or not source.is_file():
        return {}
    wanted = [start for start in starts if start in scenes.starts][:MOST_PICTURES]

    def still(start: int) -> str:
        middle = (start + scenes.end(start)) // 2
        return extract_video_frame_at_frame(source, PICTURES, f"scene_{middle}", middle)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(wanted, pool.map(still, wanted)))


def _starts(data: dict[str, Any]) -> list[int]:
    return [int(start) for start in data.get("starts") or []]


def _start(app: Any, label: str, *arguments: str) -> None:
    if getattr(app, "queue_running", False):
        raise ValueError("ARP is working on the film. Try again when it has finished.")
    ok, message = app.start_background_command(label, [sys.executable, "-u", "-m", "ai_remaster_gui.scene_run", *arguments], stage_key=scene_settings.KEY)
    if not ok:
        raise ValueError(message)


def _find(app: Any, _data: dict[str, Any]) -> None:
    if not pipeline_source_text(app.settings):
        raise ValueError("Choose a film on the Overview tab first.")
    app.settle_source_frames()
    _start(app, "The search for scenes", "find")


def _to_shots(app: Any, _data: dict[str, Any]) -> None:
    """Divide the shot list like the scenes. Shots that begin and end as before keep their coloured stills."""
    if getattr(app, "queue_running", False):
        raise ValueError("ARP is working on the film. Try again when it has finished.")
    if scene_settings.load(app.settings) is None:
        raise ValueError("Find the scenes of the film first.")
    film = app.settings.get("shots", {}).get("outpainted_video", "")
    if not film or not resolve(film).is_file():
        raise ValueError(app.missing_step("shots", "Run Shot Detection first."))
    command = [*app.local_command_for("shots", run_flags=False), "--cuts-from", rel(scene_settings.file_for(app.settings)), "--take-cuts"]
    ok, message = app.start_background_command("Shot Detection", command, stage_key="shots")
    if not ok:
        raise ValueError(message)


def _try(app: Any, data: dict[str, Any]) -> None:
    changed = scene_settings.changed(app.settings)
    content = _trial(app, [start for start in _starts(data) if start in changed])
    if not content["scenes"]:
        raise ValueError("These scenes are set like the rest of the film. Change a step first.")
    if problem := app.prepare_scene_steps(content):
        raise ValueError(problem)
    _start(app, "The trial of single scenes", "try", "--plan", str(scene_settings.plan_file(content)))


def _changing(change: Callable[[scene_settings.Settings, dict[str, Any]], None]) -> Callable[[Any, dict[str, Any]], None]:
    def act(app: Any, data: dict[str, Any]) -> None:
        change(app.settings, data)
        app.hydrate_stage_inputs()  # the later steps work on the film with its changed scenes, or no longer
    return act


def _suggest(app: Any, _data: dict[str, Any]) -> None:
    scene_advice.apply(app)
    app.hydrate_stage_inputs()


ACTIONS: dict[str, Callable[[Any, dict[str, Any]], None]] = {
    "find": _find,
    "try": _try,
    "suggest": _suggest,
    "to-shots": _to_shots,
    "choose": _changing(lambda settings, data: scene_settings.choose(
        settings, _starts(data), str(data.get("step", "")), str(data.get("mode", "")), data.get("values"))),
    "reset": _changing(lambda settings, data: scene_settings.reset(settings, _starts(data))),
    "split": _changing(lambda settings, data: scene_settings.split(settings, int(data["frame"]))),
    "join": _changing(lambda settings, data: scene_settings.join(settings, int(data["start"]))),
}
