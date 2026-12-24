"""What a film needs, judged from the condition of its scenes.

A step that hardly touches a clean picture is switched on for the whole film as soon as a good part of the film needs
it. The dust repair is switched on as well where the whole print is a little dirty and no single scene stands out. The
stabiliser does touch a clean picture: a pan that it takes for weave gets worse. It is used only where a scene weaves.
"""

from __future__ import annotations

import sys
from typing import Any

from . import scene_settings, stage_plan
from .config import SCRIPTS

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import scene_condition as condition  # noqa: E402

NEEDS: dict[str, tuple[str, ...]] = {"denoise": ("noise",), "deflicker": ("flicker",), "stabilize": ("weave",), "dust": ("dust", "scratches")}
WHOLE_FILM = {"denoise": 0.25, "deflicker": 0.25, "stabilize": 0.6, "dust": 0.25}   # share of the film that needs the step
FIRST_CHOICE = {"denoise": {"method": "motion", "preset": "balanced"}, "deflicker": {"method": "motion"}}
STRONG = {"method": "motion", "preset": "strong"}

Levels = dict[int, dict[str, int]]


def levels(scenes: scene_settings.SceneList) -> Levels:
    """For every scene what is to be repaired in it: 1 visible, 2 strong. A clean scene has an empty entry."""
    if not scenes.looks:
        return {}
    if scenes.levels is None:
        scenes.levels = {}
        for start in scenes.starts:
            values = condition.of_scene(scenes.looks, start, scenes.end(start))
            scenes.levels[start] = {name: level for name, value in values.items() if (level := condition.level(name, value))}
    return scenes.levels


def _share(scenes: scene_settings.SceneList, starts: list[int]) -> float:
    return sum(scenes.end(start) - start for start in starts) / max(1, scenes.frames)


def suggest(settings: scene_settings.Settings, scenes: scene_settings.SceneList) -> dict[str, Any]:
    """`film`: settings of the steps to switch on; `scenes`: {start: {step: choice}} for the scenes that differ."""
    found = levels(scenes)
    film: dict[str, dict[str, str]] = {}
    single: dict[int, dict[str, dict[str, Any]]] = {}
    for step, names in NEEDS.items():
        worst = {start: max((found.get(start, {}).get(name, 0) for name in names), default=0) for start in scenes.starts}
        needing = [start for start, level in worst.items() if level]
        dusty = step == "dust" and condition.lightly_dirty(scenes.looks)
        if not needing and not dusty:
            continue
        first = dict(FIRST_CHOICE.get(step, {}))
        if step == "denoise" and _share(scenes, [start for start in needing if worst[start] == 2]) >= 0.5:
            first = dict(STRONG)
        on = stage_plan.flag(settings, step) and settings.get(step, {}).get("method") != "off"
        whole = on or dusty or _share(scenes, needing) >= WHOLE_FILM[step]
        if whole and not on:
            film[step] = first
        now = {**scene_settings.values_of(settings, step), **({} if on else first)}
        if not whole:
            chosen = {start: {"mode": scene_settings.OWN, "values": {**now, **(STRONG if step == "denoise" and worst[start] == 2 else {})}} for start in needing}
        elif step == "stabilize":
            chosen = {start: {"mode": scene_settings.SKIP} for start, level in worst.items() if not level}
        elif step == "denoise" and now.get("preset") != "strong":
            chosen = {start: {"mode": scene_settings.OWN, "values": {**now, **STRONG}} for start in needing if worst[start] == 2}
        else:
            chosen = {}
        allowed = scene_settings.STEP_FIELDS[step]
        for start, choice in chosen.items():
            if "values" in choice:
                choice["values"] = {key: value for key, value in choice["values"].items() if key in allowed}
            single.setdefault(start, {})[step] = choice
    return {"film": film, "scenes": single}


def open_changes(settings: scene_settings.Settings, scenes: scene_settings.SceneList) -> dict[str, Any]:
    """What of the suggestion is not set up yet. What the user chose for a scene stays."""
    advice = suggest(settings, scenes)
    changes: dict[int, dict[str, dict[str, Any] | None]] = {}
    for start in scenes.starts:
        wanted, chosen = advice["scenes"].get(start, {}), scenes.settings.get(start, {})
        for step in NEEDS:
            now = chosen.get(step)
            if now and not now.get(scene_settings.SUGGESTED):
                continue
            plain = {key: value for key, value in now.items() if key != scene_settings.SUGGESTED} if now else None
            if plain != wanted.get(step):
                changes.setdefault(start, {})[step] = wanted.get(step)
    return {"film": advice["film"], "scenes": changes, "advice": advice}


def state(settings: scene_settings.Settings, scenes: scene_settings.SceneList, titles: dict[str, str]) -> dict[str, Any] | None:
    """For the page: how many scenes show what, and what ARP would do about it."""
    found = levels(scenes)
    if not found:
        return None
    changes = open_changes(settings, scenes)
    advice = changes["advice"]
    on = [step for step in NEEDS if step in advice["film"] or stage_plan.flag(settings, step)]
    single = {step: [choice[step] for choice in advice["scenes"].values() if step in choice] for step in NEEDS}
    return {
        "levels": {start: shown for start, shown in found.items() if shown},
        "counts": {name: sum(name in shown for shown in found.values()) for name in condition.LEVELS},
        "light_dust": condition.lightly_dirty(scenes.looks) and not any("dust" in shown for shown in found.values()),
        "film": [titles[step] for step in on],
        "scenes": [
            {"title": titles[step], "count": len(choices), "mode": "skip" if choices[0]["mode"] == scene_settings.SKIP else "strong" if step in on else "own"}
            for step, choices in single.items() if choices
        ],
        "open": bool(changes["film"] or changes["scenes"]),
    }


def waiting(settings: scene_settings.Settings) -> str:
    """What a film without any repair step waits for: "search" to be judged, "set_up" to have the advice followed, or "" for nothing."""
    if not settings.get("global", {}).get("source") or any(stage_plan.flag(settings, step) for step in stage_plan.VIDEO_STAGES):
        return ""
    scenes = scene_settings.load(settings)
    if scenes is None or not levels(scenes):
        return "search"
    changes = open_changes(settings, scenes)
    return "set_up" if changes["film"] or changes["scenes"] else ""


def apply(app: Any) -> None:
    """Set the film and its scenes up as suggested."""
    scenes = scene_settings.load(app.settings)
    if scenes is None or not levels(scenes):
        raise ValueError("Find the scenes of the film first.")
    changes = open_changes(app.settings, scenes)
    for step, values in changes["film"].items():
        if values:
            app.update_settings(step, values)
    if changes["film"]:
        app.update_settings("global", {step: "true" for step in changes["film"]})
    scene_settings.store_suggested(app.settings, changes["scenes"])
