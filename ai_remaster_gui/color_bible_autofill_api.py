"""What the Color Bible page asks for and sends: proposals, decisions, drawings, background jobs."""

from __future__ import annotations

import base64
import binascii
import sys
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from . import color_bible_autofill as autofill
from .color_bible_service import ColorBibleService
from .color_science import srgb_to_lab
from .paths import rel
from .shot_masks import shot_spans
from .things_in_film import USUAL_COLOURS

FIND_LABEL, MASKS_LABEL = "Find objects for the Color Bible", "Make Color Bible masks"


def _usual_colour(item: autofill.Proposal) -> dict[str, Any] | None:
    """The colour that such a thing nearly always has. It comes first where the stills have quite another one."""
    colour = "" if item.entity_id else USUAL_COLOURS.get(item.label.casefold(), "")
    if not colour:
        return None
    usual = srgb_to_lab(np.uint8([[int(colour[place:place + 2], 16) for place in (1, 3, 5)]]))[0]
    best = next((shot for shot in item.shots if shot.shot == item.best_shot), item.shots[0])
    return {"colour": colour, "first": bool(np.hypot(*(usual[1:] - np.array(best.lab[1:]))) > 10)}


def _proposals(app: Any) -> dict[str, Any]:
    try:
        space = autofill.workspace(app.settings)
    except ValueError as exc:
        return {"ready": False, "reason": str(exc), "proposals": [], "jobs": [], "notes": [], "seen": [], "stills": [], "entries": [], "decided": [], "elsewhere": []}
    spans = shot_spans(space.manifest)
    stills = autofill.film_stills(space, spans)
    content = autofill.load(space)
    with ColorBibleService(db_path=space.db_path) as service:
        names = sorted({item.name for item in service.list_objects(space.film_id)}, key=str.casefold)
        decided = autofill.decided_here(space, service, content.proposals)
        elsewhere = autofill.colours_of_other_films(space, service)
    reason = ""
    if not spans:
        reason = "The film of this shot list was not found, or every shot is switched off."
    elif not stills:
        reason = "The shots have no coloured stills yet. Make them on the References page first."
    return {
        "ready": not reason, "reason": reason, "film_id": space.film_id, "labels": content.labels, "updated_at": content.updated_at,
        "proposals": [{**asdict(item), "usual": _usual_colour(item)} for item in content.proposals], "jobs": [asdict(item) for item in content.jobs],
        "notes": content.notes, "seen": content.seen, "entries": names, "decided": decided, "elsewhere": elsewhere, "shot_count": len(spans),
        "stills": [{"shot": number, "grey": rel(still.grey), "colour": rel(still.colour)} for number, still in stills.items()],
    }


def state(app: Any) -> dict[str, Any]:
    shown = _proposals(app)
    return {
        **shown,
        "recognition": autofill.installed_recogniser(app.settings, say=lambda _text: None) is not None,
        "tracker": autofill.installed_tracker(app.settings) is not None,
        "labels": shown.get("labels") or autofill.DEFAULT_LABELS,
    }


def waiting(settings: dict[str, dict[str, str]]) -> dict[str, Any]:
    """What the Color Bible still wants from the user, for the "next step" line of every page."""
    try:
        content = autofill.load(autofill.workspace(settings))
    except ValueError:
        return {"searched": False, "open": 0, "masks": 0}
    return {
        "searched": bool(content.updated_at),
        "open": sum(item.status == "open" for item in content.proposals),
        "masks": sum(not item.error for item in content.jobs),
    }


def _start(app: Any, label: str, *arguments: str) -> str:
    ok, message = app.start_background_command(label, [sys.executable, "-u", "scripts/color_bible_autofill.py", *arguments])
    if not ok:
        raise ValueError(message)
    return message


def _find(app: Any, data: dict[str, Any]) -> dict[str, Any]:
    labels = ", ".join(part.strip() for part in str(data.get("labels") or autofill.DEFAULT_LABELS).split(",") if part.strip())
    # "--labels=...": a list that starts with a dash is still a list.
    return {"message": _start(app, FIND_LABEL, "find", f"--labels={labels}")}


def _masks(app: Any, _data: dict[str, Any]) -> dict[str, Any]:
    return {"message": _start(app, MASKS_LABEL, "masks")}


def _decide(app: Any, data: dict[str, Any]) -> dict[str, Any]:
    colour_shot = data.get("colour_shot")
    autofill.decide(
        app.settings, str(data.get("id", "")), str(data.get("action", "")), name=str(data.get("name", "")),
        shots=data.get("shots"), colour_shot=None if colour_shot is None else int(colour_shot), colour=str(data.get("colour", "")),
        colour_from=str(data.get("colour_from", "")),
    )
    return _proposals(app)


def _draw(app: Any, data: dict[str, Any]) -> dict[str, Any]:
    if app.process and app.process.poll() is None:
        raise ValueError("Wait until the running step is finished, then save the drawing.")
    try:
        picture = base64.b64decode(str(data.get("image", "")).split(",", 1)[-1], validate=True)
    except binascii.Error as exc:
        raise ValueError("The drawing could not be read.") from exc
    name = autofill.draw_object(app.settings, int(data.get("shot", -1)), str(data.get("name", "")), picture)
    return {"message": _start(app, FIND_LABEL, "find", f"--drawn={name}")}


ACTIONS: dict[str, Callable[[Any, dict[str, Any]], dict[str, Any]]] = {
    "find": _find, "masks": _masks, "decide": _decide, "draw": _draw,
}
