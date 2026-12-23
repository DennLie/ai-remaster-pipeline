"""Single scenes of a film that are restored in another way than the rest of it.

The scenes are counted on the film as it was chosen, before any restoration. For each scene and each
restoration step a person can say "own settings" or "leave out"; every other scene follows the film.
Only the scenes that differ are restored once more, and are then put into the restored film.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import stage_plan
from .config import ROOT, SCRIPTS
from .manifests import replace_file
from .media import pipeline_source_text
from .models import STAGES
from .naming import aid
from .paths import rel, resolve, resolve_video_source

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from scene_condition import Look, as_rows, from_rows  # noqa: E402

KEY = "scenes"
VERSION = 1
OWN, SKIP = "own", "skip"
SUGGESTED = "suggested"  # marks a choice that ARP made and may change again
FOLDER = ROOT / "manifests" / "scenes"
RESULTS = ROOT / "intermediate" / "scenes"
WORK = ROOT / ".cache" / "scenes"

Settings = dict[str, dict[str, str]]
Step = tuple[str, dict[str, str]]
Output = Callable[[Settings, str, str], str]  # (settings, step, its input) -> its result

# What can differ from scene to scene. The rest belongs to the computer or to the film as a whole.
STEP_FIELDS: dict[str, tuple[str, ...]] = {
    "denoise": ("method", "preset"),
    "deflicker": ("method", "strength", "max_correction", "window"),
    "enhancement": ("method", "preset", "mix"),
    "cleanup": ("devignette", "dearchive", "source_fidelity", "ai_descratch", "scratch_sensitivity"),
    "stabilize": ("smoothing", "max_shift", "max_angle", "zoom"),
    "dust": ("detector", "sensitivity", "repair", "dilate", "radius"),
    "detail": ("method", "preset", "mix"),
}
# A field is asked for only while another one has one of these values.
SHOWN_WITH: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "denoise": {"preset": ("method", ("motion", "hqdn3d", "nlmeans", "bm3d"))},
    "deflicker": {"strength": ("method", ("arp",)), "max_correction": ("method", ("arp",)), "window": ("method", ("ffmpeg_median", "ffmpeg_am"))},
    "enhancement": {
        "preset": ("method", ("unsharp", "cas", "multiscale", "richardson_lucy")),
        "mix": ("method", ("unsharp", "cas", "multiscale", "richardson_lucy", "nafnet", "restormer")),
    },
    "cleanup": {"source_fidelity": ("dearchive", ("true",)), "scratch_sensitivity": ("ai_descratch", ("true",))},
    "dust": {"radius": ("repair", ("telea",))},
    "detail": {key: ("method", ("unsharp", "cas", "multiscale", "richardson_lucy")) for key in ("preset", "mix")},
}
# Experiments that need a confirmation of their own stay on the page of their step. A step that is off is left out.
LEFT_OUT: dict[tuple[str, str], tuple[str, ...]] = {
    ("denoise", "method"): ("off",), ("enhancement", "method"): ("off",), ("detail", "method"): ("off",),
    ("deflicker", "method"): ("off", "localized_research", "localized_stream"),
    ("dust", "detector"): (
        "ridge", "dart", "bopb", "patchcore", "padim", "experimental_e2", "film_artefact_segmenter", "cnn_blotches", "correl_net", "temporal_scratch",
    ),
    ("dust", "repair"): ("propainter", "dart"),
}
# Bookkeeping of one run or of one computer; it must not make a scene look different from the film.
_NOT_A_CHOICE = {"output", "input_video", "force", "dry_run"}

_lock = threading.RLock()
_loaded: dict[str, tuple[tuple[int, int], "SceneList"]] = {}


@dataclass
class SceneList:
    source: str
    frames: int
    fps: float
    starts: list[int]
    # {first frame of the scene: {step: {"mode": OWN or SKIP, "values": {...}}}}
    settings: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)
    size: int = -1  # of the film's file
    looks: list[Look] = field(default_factory=list)  # what was measured on the film
    levels: dict[int, dict[str, int]] | None = field(default=None, repr=False)  # judged from the looks when first asked for

    def end(self, start: int) -> int:
        index = bisect_right(self.starts, start)
        return self.starts[index] if index < len(self.starts) else self.frames


# ------------------------------------------------------------------------------ the list on disk


def file_for(settings: Settings) -> Path | None:
    source = pipeline_source_text(settings)
    if not source:
        return None
    film = resolve_video_source(source)
    name = aid.film_name(film)
    identity = {"v": 1, "kind": KEY, "source": aid.safe_stem(name)}
    path = FOLDER / aid.artifact_name(aid.source_word(name), KEY, identity, "json")
    known = _read(path)
    # A film that was moved keeps its list. Another film with the same name gets one of its own.
    if known is None or known.source == source or known.size == _size(film):
        return path
    return FOLDER / aid.artifact_name(aid.source_word(name), KEY, {**identity, "path": rel(film)}, "json")


def _size(film: Path) -> int:
    try:
        return film.stat().st_size
    except OSError:
        return 0


def load(settings: Settings) -> SceneList | None:
    path = file_for(settings)
    return _read(path) if path is not None else None


def _read(path: Path) -> SceneList | None:
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        known = _loaded.get(str(path))
        if known and known[0] == stamp:
            return known[1]
        content = json.loads(path.read_text(encoding="utf-8"))
        scenes = SceneList(
            source=str(content["source"]), frames=int(content["frames"]), fps=float(content["fps"]), starts=[int(start) for start in content["starts"]],
            settings={int(start): steps for start, steps in content.get("settings", {}).items()}, size=int(content.get("size", -1)),
            looks=list(from_rows(content.get("looks", []))),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    _loaded[str(path)] = (stamp, scenes)
    return scenes


def _store(settings: Settings, scenes: SceneList) -> None:
    path = file_for(settings)
    assert path is not None
    replace_file(path, json.dumps({
        "version": VERSION, "source": scenes.source, "size": scenes.size, "frames": scenes.frames, "fps": scenes.fps, "starts": scenes.starts,
        "settings": {str(start): scenes.settings[start] for start in sorted(scenes.settings) if scenes.settings[start]},
        "looks": as_rows(scenes.looks),
    }, separators=(",", ":")) + "\n")
    _loaded.pop(str(path), None)


def _edited(settings: Settings) -> SceneList:
    """A copy to change; the loaded list is shared."""
    scenes = load(settings)
    if scenes is None:
        raise ValueError("Find the scenes of the film first.")
    return replace(scenes, starts=list(scenes.starts), settings=copy.deepcopy(scenes.settings), levels=None)


def store_found(settings: Settings, frames: int, fps: float, starts: list[int], looks: list[Look] | None = None) -> int:
    """Save newly found scenes. A scene that begins and ends where it did keeps its settings; returns how many could not."""
    with _lock:
        old = load(settings)
        source = pipeline_source_text(settings)
        found = SceneList(source, frames, fps, sorted({0, *(start for start in starts if 0 < start < frames)}), size=_size(resolve_video_source(source)), looks=looks or [])
        lost = 0
        for start, steps in (old.settings if old else {}).items():
            if old and start in found.starts and old.end(start) == found.end(start):
                found.settings[start] = steps
            elif steps:
                lost += 1
        _store(settings, found)
        return lost


def split(settings: Settings, frame: int) -> None:
    """Begin a new scene at this frame. Both parts keep the settings of the scene."""
    with _lock:
        scenes = _edited(settings)
        if not 0 < frame < scenes.frames or frame in scenes.starts:
            raise ValueError("Choose a moment inside the scene.")
        before = scenes.starts[bisect_right(scenes.starts, frame) - 1]
        scenes.starts = sorted([*scenes.starts, frame])
        if scenes.settings.get(before):
            scenes.settings[frame] = copy.deepcopy(scenes.settings[before])
        _store(settings, scenes)


def join(settings: Settings, start: int) -> None:
    """Make this scene a part of the one before it, with the settings of that one."""
    with _lock:
        scenes = _edited(settings)
        if start not in scenes.starts or start == 0:
            raise ValueError("This scene has none before it.")
        scenes.starts.remove(start)
        scenes.settings.pop(start, None)
        _store(settings, scenes)


def choose(settings: Settings, starts: list[int], step: str, mode: str, values: dict[str, Any] | None = None) -> None:
    """Say how one step treats these scenes: with its OWN settings, SKIP it, or like the film (no mode)."""
    if step not in STEP_FIELDS or mode not in ("", OWN, SKIP):
        raise ValueError("Choose a restoration step and what it does with the scene.")
    own = _own_values(step, values or {})
    if mode == OWN:
        refuse_blocked(settings, step, own)
    with _lock:
        scenes = _edited(settings)
        if not starts or not set(starts) <= set(scenes.starts):
            raise ValueError("Choose at least one scene of this film.")
        for start in starts:
            steps = scenes.settings.setdefault(start, {})
            if mode == OWN:
                steps[step] = {"mode": OWN, "values": own}
            elif mode == SKIP:
                steps[step] = {"mode": SKIP}
            else:
                steps.pop(step, None)
        _store(settings, scenes)


def store_suggested(settings: Settings, changes: dict[int, dict[str, dict[str, Any] | None]]) -> None:
    """Take over what ARP suggests for single scenes; None lets a step follow the film again."""
    with _lock:
        scenes = _edited(settings)
        for start, steps in changes.items():
            chosen = scenes.settings.setdefault(start, {})
            for step, choice in steps.items():
                if choice is None:
                    chosen.pop(step, None)
                else:
                    chosen[step] = {**choice, SUGGESTED: True}
        _store(settings, scenes)


def reset(settings: Settings, starts: list[int]) -> None:
    with _lock:
        scenes = _edited(settings)
        for start in starts:
            scenes.settings.pop(start, None)
        _store(settings, scenes)


def _field_kinds(step: str) -> dict[str, tuple[str, str, str]]:
    stage = next(stage for stage in STAGES if stage.key == step)
    return {key: (label, kind, default) for key, label, kind, default in stage.fields}


def fields(step: str) -> list[tuple[str, str, str, str]]:
    """(key, label, kind, default) of what can differ from scene to scene."""
    kinds = _field_kinds(step)
    rows = []
    for key in STEP_FIELDS[step]:
        label, kind, default = kinds[key]
        if kind.startswith("select:"):
            kind = "select:" + "|".join(option for option in kind[7:].split("|") if option not in LEFT_OUT.get((step, key), ()))
        rows.append((key, label, kind, default))
    return rows


def _own_values(step: str, values: dict[str, Any]) -> dict[str, str]:
    checked = {}
    for key, label, kind, _default in fields(step):
        if key not in values:
            continue
        value = str(values[key]).strip()
        if kind.startswith("select:") and value not in kind[7:].split("|") or kind == "checkbox" and value not in ("true", "false"):
            raise ValueError(f"{label}: this choice is not available for a single scene.")
        if kind == "number" or kind.startswith("range:"):
            low, high = (float(part) for part in kind[6:].split("|")[:2]) if kind.startswith("range:") else (0.0, float("inf"))
            if not low <= float(value) <= high:
                raise ValueError(f"{label}: choose a number from {low:g} to {high:g}.")
        checked[key] = value
    return checked


def refuse_blocked(settings: Settings, step: str, values: dict[str, str]) -> None:
    from .commercial_policy import stage_issue

    if problem := stage_issue({**settings, step: {**settings.get(step, {}), **values}}, step):
        raise ValueError(problem)


# ------------------------------------------------------------------------------ what differs


def steps_in_order(settings: Settings) -> list[str]:
    """The restoration steps that a scene can change: all of them before the film goes on to the rest."""
    keys = stage_plan.canonical_order(settings)
    first = next((index for index, key in enumerate(keys) if key in stage_plan.ARTIFACT_STAGES and stage_plan.enabled(settings, key)), len(keys))
    return [key for key in keys[:first] if key in stage_plan.VIDEO_STAGES]


def values_of(settings: Settings, step: str) -> dict[str, str]:
    known = {key: default for key, (_label, _kind, default) in _field_kinds(step).items()}
    stored = {key: str(value) for key, value in settings.get(step, {}).items() if key in known and key not in _NOT_A_CHOICE}
    return {**known, **stored}


def film_steps(settings: Settings) -> list[Step]:
    return [(key, values_of(settings, key)) for key in steps_in_order(settings) if stage_plan.flag(settings, key)]


def scene_steps(settings: Settings, choices: dict[str, dict[str, Any]]) -> list[Step]:
    steps = []
    for key in steps_in_order(settings):
        choice = choices.get(key, {})
        mode = choice.get("mode", "")
        if mode == OWN:
            steps.append((key, {**values_of(settings, key), **choice.get("values", {})}))
        elif mode != SKIP and stage_plan.flag(settings, key):
            steps.append((key, values_of(settings, key)))
    return steps


def changed(settings: Settings) -> list[int]:
    """First frames of the scenes that are restored in another way than the film."""
    scenes = load(settings)
    if scenes is None or not scenes.settings:
        return []
    film = film_steps(settings)
    return [start for start in sorted(scenes.settings) if start in scenes.starts and scene_steps(settings, scenes.settings[start]) != film]


def in_order(settings: Settings, keys: list[str]) -> list[str]:
    """The order of the steps, with the exchange of single scenes right after the restoration."""
    if KEY in keys or not changed(settings):
        return keys
    first = next((index for index, key in enumerate(keys) if key in stage_plan.ARTIFACT_STAGES and stage_plan.enabled(settings, key)), len(keys))
    return [*keys[:first], KEY, *keys[first:]]


# ------------------------------------------------------------------------------ what is computed


def output_for(film: str) -> str:
    """The restored film with its changed scenes. It keeps the name of the film, and so do all later results."""
    if not film:
        return ""
    folder = hashlib.sha256(rel(resolve(film)).encode()).hexdigest()[:16]
    return rel(RESULTS / folder / f"{Path(aid.film_name(resolve(film))).stem}.mkv")


def with_scenes(settings: Settings, film: str) -> str:
    """What the steps after the restoration work on."""
    return output_for(film) if film and changed(settings) else film


def plan(settings: Settings, output: Output, *, only: list[int] | None = None, ready: Callable[[str], bool] = lambda _step: True) -> dict[str, Any]:
    """Everything a run needs to know. `only` names scenes to try before the film itself is restored."""
    scenes = load(settings)
    film = film_steps(settings)
    inputs = [pipeline_source_text(settings)]
    for key, _values_used in film:
        inputs.append(output(settings, key, inputs[-1]))
    rows = []
    for start in changed(settings) if only is None else only:
        assert scenes is not None
        steps = scene_steps(settings, scenes.settings.get(start, {}))
        same = 0
        while same < min(len(film), len(steps)) and film[same] == steps[same]:
            same += 1
        while same and not ready(film[same - 1][0]):
            same -= 1
        rows.append({"start": start, "end": scenes.end(start), "input": inputs[same], "steps": [[key, values] for key, values in steps[same:]]})
    return {
        "version": VERSION, "film": inputs[-1], "output": output_for(inputs[-1]), "frames": scenes.frames if scenes else 0,
        "profile": str(settings.get("cloud", {}).get("intermediate_format") or "high"), "scenes": rows,
    }


def plan_file(content: dict[str, Any]) -> Path:
    """Stored under its own content, so that an edited scene is a new plan."""
    text = json.dumps(content, indent=1, sort_keys=True) + "\n"
    path = WORK / "plans" / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.json"
    if not path.is_file():
        replace_file(path, text)
    return path


def result_of(content: dict[str, Any], scene: dict[str, Any]) -> Path:
    """Where the restored scene is kept. The name says what it was made from and how."""
    source = resolve(scene["input"])
    try:
        stat = source.stat()
        stamp = [stat.st_size, stat.st_mtime_ns]
    except OSError:
        stamp = []
    identity = json.dumps([VERSION, str(source), stamp, scene["start"], scene["end"], scene["steps"], content["profile"]], sort_keys=True)
    token = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return resolve(content["output"]).parent / "scenes" / f"{scene['start']:08d}_{token}.mkv"
