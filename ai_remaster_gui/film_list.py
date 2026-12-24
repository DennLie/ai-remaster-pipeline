"""Films and scenes: several films, clips or parts of a film side by side, each with its own settings.

The list lives next to ARP's settings file. The film on screen is always the one in ``app.settings``;
its line in the list is brought up to date when another film is opened.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import color_bible_autofill as autofill
from . import color_bible_autofill_api as autofill_api
from .commercial_policy import pipeline_issues
from .config import SETTINGS_FILE, VIDEO_EXTS
from .file_dialogs import browse_source_paths
from .manifests import replace_file
from .paths import rel, resolve_video_source
from .project_io import load_project_payload, project_payload

FILE = SETTINGS_FILE.with_name(f"{SETTINGS_FILE.stem}.films.json")
# These belong to the computer and to its user, not to one film.
SHARED_STAGES = ("cloud",)
SHARED_GLOBAL = (
    "commercial_model_guard", "non_commercial_benchmark_override", "auto_free_vram", "ic_lora_audited",
    "gemma_encoder_audited", "weight_vgg19_audited", "company_revenue_under_10m_usd", "last_browse_dir",
)
PREPARE, FINISH = "prepare", "finish"

Film = dict[str, Any]


def load() -> dict[str, Any]:
    try:
        content = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        content = {}
    if not isinstance(content, dict):
        content = {}
    films = content.get("films")
    films = [film for film in films if isinstance(film, dict) and film.get("id")] if isinstance(films, list) else []
    return {"current": str(content.get("current", "")), "films": films}


def _store(content: dict[str, Any]) -> None:
    replace_file(FILE, json.dumps(content, indent=1) + "\n")


def _source(settings: dict[str, dict[str, str]]) -> str:
    return str(settings.get("global", {}).get("source", "")).strip()


def _find(content: dict[str, Any], film_id: str) -> Film:
    film = next((item for item in content["films"] if item["id"] == film_id), None)
    if film is None:
        raise ValueError("This film is no longer in the list.")
    return film


def _same_file(first: str, second: str) -> bool:
    return bool(first and second) and resolve_video_source(first) == resolve_video_source(second)


def _new(source: str, settings: dict[str, dict[str, str]], *, fresh: bool = False, project: str = "") -> Film:
    return {
        "id": uuid.uuid4().hex, "source": source, "settings": project_payload(settings)["settings"],
        "fresh": fresh, "project": project, "percent": 0, "note": "",
    }


def _current(app: Any, content: dict[str, Any]) -> Film | None:
    """The line of the film on screen; it is made when that film has none yet."""
    source = _source(app.settings)
    if not source:
        content["current"] = ""
        return None
    film = next((item for item in content["films"] if item["id"] == content["current"]), None)
    if film is None or not _same_file(film["source"], source):
        film = next((item for item in content["films"] if _same_file(item["source"], source)), None)
    if film is None:
        film = _new(source, app.settings)
        content["films"].append(film)
    content["current"] = film["id"]
    return film


def keep(app: Any, note: str | None = None) -> None:
    """Write the settings and the progress of the film on screen into its line."""
    content = load()
    film = _current(app, content)
    if film is None:
        return
    film.update(
        settings=project_payload(app.settings)["settings"], fresh=False,
        project=str(app.project_path or ""), percent=app.phase_progress()["global"]["percent"],
    )
    if note is not None:
        film["note"] = note
    _store(content)


def refuse_same_name(source: Path, ignore: str = "") -> None:
    """Results are stored under the name of the film file, so two different films may not share one."""
    for film in load()["films"]:
        other = resolve_video_source(film["source"])
        if film["id"] != ignore and other != source and other.stem.casefold() == source.stem.casefold() and other.exists():
            raise ValueError(
                f"{other.parent} already holds another film named {other.stem}, and ARP stores results under that name. "
                "Rename one of the two files, or remove the other film from the list."
            )


def _busy(app: Any) -> None:
    if app.queue_running or (app.process and app.process.poll() is None):
        raise ValueError("Wait until the running step is finished, or stop it, before changing the film.")


def _show(app: Any, film_id: str) -> None:
    keep(app)
    content = load()
    film = _find(content, film_id)
    if not resolve_video_source(film["source"]).exists():
        raise ValueError(f"The film file was not found: {film['source']}")
    shared = {stage: dict(app.settings.get(stage, {})) for stage in SHARED_STAGES}
    shared_global = {key: app.settings["global"][key] for key in SHARED_GLOBAL if key in app.settings["global"]}
    settings = load_project_payload({**project_payload({}), "settings": film["settings"]})
    settings.update(shared)
    settings["global"].update(shared_global)
    if film["fresh"]:
        settings["global"].update(source="", source_images="", source_sequence_preview="", section_start="0", section_end="")
    app.settings = settings
    app.project_path = Path(film["project"]) if film["project"] else None
    app.remember_project_path()
    content["current"] = film_id
    _store(content)
    if film["fresh"]:
        app.update_settings("global", {"source": film["source"]})
    else:
        app.restore_image_sequence_source()
        app.hydrate_stage_inputs("")
        app.save()
    app.log.append(f"Opened film: {film['source']}")


def open_film(app: Any, data: dict[str, Any]) -> None:
    _busy(app)
    _show(app, str(data.get("id", "")))


def open_known(app: Any, source: Path) -> bool:
    """Choosing a film again that is in the list brings its settings back."""
    known = next((film for film in load()["films"] if _same_file(film["source"], str(source))), None)
    if known is None or _same_file(_source(app.settings), str(source)):
        return False
    open_film(app, known)
    return True


def add_films(app: Any, paths: Iterable[Path]) -> None:
    """New lines with the settings of the film on screen; the first one opens."""
    _busy(app)
    keep(app)
    content = load()
    first = ""
    for path in paths:
        film = next((item for item in content["films"] if _same_file(item["source"], str(path))), None)
        if film is None:
            refuse_same_name(path)
            film = _new(rel(path), app.settings, fresh=True)
            content["films"].append(film)
            _store(content)
        first = first or film["id"]
    if first:
        _show(app, first)


def _add(app: Any, _data: dict[str, Any]) -> None:
    _busy(app)
    app.select_source_paths(browse_source_paths(_source(app.settings)))


def _add_part(app: Any, _data: dict[str, Any]) -> None:
    """The same film once more, so that another part of it can be marked."""
    _busy(app)
    keep(app)
    content = load()
    film = _current(app, content)
    if film is None:
        raise ValueError("Choose a film first.")
    part = _new(film["source"], app.settings)
    content["films"].insert(content["films"].index(film) + 1, part)
    content["current"] = part["id"]
    _store(content)
    app.project_path = None
    app.remember_project_path()


def _remove(app: Any, data: dict[str, Any]) -> None:
    """Takes a line out of the list. No file is deleted."""
    _busy(app)
    content = load()
    film = _find(content, str(data.get("id", "")))
    if film["id"] == content["current"]:
        raise ValueError("Open another film first, then remove this one.")
    content["films"].remove(film)
    _store(content)


def _part(settings: dict[str, dict[str, str]]) -> tuple[float, float]:
    def seconds(key: str) -> float:
        try:
            return max(0.0, float(settings.get("global", {}).get(key) or 0))
        except ValueError:
            return 0.0
    return seconds("section_start"), seconds("section_end")


def state(app: Any, percent: int) -> dict[str, Any]:
    content = load()
    before = json.dumps(content)
    current = _current(app, content)
    if json.dumps(content) != before:
        _store(content)
    rows = []
    for film in content["films"]:
        here = film is current
        start, end = _part(app.settings if here else film["settings"])
        path = resolve_video_source(film["source"])
        rows.append({
            "id": film["id"], "name": path.name, "source": film["source"], "start": 0 if film["fresh"] else start,
            "end": 0 if film["fresh"] else end, "percent": percent if here else film["percent"],
            "note": film["note"], "current": here, "missing": not path.exists(),
        })
    return {"rows": rows, "run": dict(app.film_run)}


def _prepare(app: Any) -> str:
    """Everything up to the coloured stills, and the objects whose colour a person decides."""
    problem = app._run_all_worker(until="references")
    if problem or not app.colorize_enabled() or app.settings.get("colour", {}).get("method") != "osi_masked_lab":
        return problem
    if autofill_api.waiting(app.settings)["searched"]:
        return ""
    return app.run_and_wait(autofill_api.FIND_LABEL, "scripts/color_bible_autofill.py", "find", f"--labels={autofill.DEFAULT_LABELS}")


GOALS: dict[str, Callable[[Any], str]] = {PREPARE: _prepare, FINISH: lambda app: app._run_all_worker()}


def _run(app: Any, data: dict[str, Any]) -> None:
    """Take several films to the same point, one after the other. One that fails does not hold up the rest."""
    goal = GOALS[str(data.get("goal", ""))]
    keep(app)
    content = load()
    wanted = [str(film_id) for film_id in data.get("ids") or [content["current"]]]
    order = [film["id"] for film in content["films"] if film["id"] in wanted]
    if not order:
        raise ValueError("Choose at least one film.")
    with app.lock:
        if app.queue_running or (app.process and app.process.poll() is None):
            raise ValueError("Something is already running.")
        app.queue_running, app.queue_stop, app.failed_run = True, "", {}
        app.film_run = {"position": 0, "total": len(order), "goal": data["goal"]}

    def work() -> None:
        try:
            for position, film_id in enumerate(order, 1):
                if app.queue_stop or app.quitting:
                    break
                app.film_run["position"] = position
                known = app.failed_run
                try:
                    if load()["current"] != film_id:
                        _show(app, film_id)
                    issues = pipeline_issues(app.settings, (stage.key for stage in app.active_stages()))
                    problem = " ".join(issues) if issues else goal(app)
                except Exception as exc:  # the next film still gets its turn
                    problem = str(exc)
                    app.log.append(f"Film {position} of {len(order)} failed: {exc}")
                if problem and not app.queue_stop and app.failed_run is known:
                    app.note_failure("", problem, Path(_find(load(), film_id)["source"]).name)  # no step of the film began
                if load()["current"] == film_id:
                    keep(app, problem)
                else:
                    _note(film_id, problem)
        finally:
            app.film_run = {}
            app.queue_running, app.queue_stop = False, ""

    threading.Thread(target=work, daemon=True).start()


def _note(film_id: str, note: str) -> None:
    content = load()
    _find(content, film_id)["note"] = note
    _store(content)


ACTIONS: dict[str, Callable[[Any, dict[str, Any]], None]] = {
    "open": open_film, "add": _add, "add-part": _add_part, "remove": _remove, "run": _run,
}


def is_several_films(paths: list[Path]) -> bool:
    return len(paths) > 1 and all(path.suffix.lower() in VIDEO_EXTS for path in paths)
