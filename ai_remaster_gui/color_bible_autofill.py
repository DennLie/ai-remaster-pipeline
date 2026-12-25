"""Fill the Color Bible: find recurring objects, propose one colour for each, a person decides.

Where objects come from, best first: masks a shot already has, objects drawn once by hand,
approved entries, and a recognition model if one is installed. Every object is then looked for
in the neighbouring shots (``still_matching``), so one drawn jacket brings its other shots along.

Proposals live in a file of their own, not in the Color Bible: nothing here can colour a
picture before a person has accepted it. One scene and a feature film take the same way; a
single shot simply gives proposals of one shot.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .color_bible_context import canonical_shot_id, find_shot_mask_archive_candidates, resolve_color_bible_context
from .color_bible_service import ColorBibleService
from .color_science import srgb_to_lab
from .config import ROOT
from .manifests import read_manifest, replace_file
from .paths import rel, resolve, safe_stem
from .rle_masks import MaskObjectMetadata, ShotMaskArchive
from .shot_masks import ShotSpan, add_to_archive, script, shot_clip, shot_spans
from .still_matching import StillMatcher
from .things_in_film import Thing, things_in_film

# "*" stands for the things that the stills themselves show most often, "clothes" for the clothes of each person. Any
# other word is looked for as it is, and one with a "-" before it is left out although the film shows it.
WHAT_THE_FILM_SHOWS = "*"
DEFAULT_LABELS = f"{WHAT_THE_FILM_SHOWS}, clothes"

# Measured on repeated camera setups of a feature: right finds were at 0.75 and above, wrong
# ones at 0.47 and below. What lies between is offered, but not ticked.
SURE, POSSIBLE = 0.70, 0.55
# A setup rarely returns after more shots than this, and the search takes about a second per shot.
NEIGHBOURS = 40
_SMALLEST, _LARGEST = 0.002, 0.8  # a sky fills up to three quarters of a picture


@dataclass(frozen=True)
class ShotStill:
    number: int
    grey: Path
    colour: Path
    start: int
    frames: int


class PackedMask:
    """A mask kept compressed: a feature film has thousands of them."""

    def __init__(self, mask: np.ndarray) -> None:
        if mask.shape[1] > 960:
            mask = cv2.resize(mask, (960, round(mask.shape[0] * 960 / mask.shape[1])), interpolation=cv2.INTER_NEAREST)
        self._data = cv2.imencode(".png", (mask > 0).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1])[1]

    def array(self) -> np.ndarray:
        return cv2.imdecode(self._data, cv2.IMREAD_GRAYSCALE)


@dataclass
class Region:
    """One object in one shot's still."""

    shot: int
    packed: PackedMask
    label: str
    source: str
    entity_type: str = "object"
    entity_id: str = ""
    variant_id: str = ""
    likeness: float = 1.0
    lab: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def mask(self) -> np.ndarray:
        return self.packed.array()


@dataclass
class ProposalShot:
    shot: int
    start_frame: int
    mask: str
    still: str
    crop: str
    lab: list[float]
    colour: str
    source: str
    ticked: bool = True


@dataclass
class Proposal:
    id: str
    label: str
    shots: list[ProposalShot]
    best_shot: int
    difference: float
    weight: float
    entity_type: str = "object"
    entity_id: str = ""
    variant_id: str = ""
    status: str = "open"
    name: str = ""
    # What accepting it wrote into the Color Bible, so that it can be taken back.
    written: list[str] = field(default_factory=list)


@dataclass
class MaskJob:
    """An accepted object whose mask still has to be carried through its shot."""

    shot: int
    start_frame: int
    mask: str
    name: str
    entity_type: str
    entity_id: str
    variant_id: str = ""
    error: str = ""


@dataclass
class Autofill:
    proposals: list[Proposal] = field(default_factory=list)
    jobs: list[MaskJob] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    updated_at: str = ""
    labels: str = ""  # what was looked for last
    seen: list[dict[str, Any]] = field(default_factory=list)  # the things that the film shows: word, stills, chosen


@dataclass(frozen=True)
class Workspace:
    """The film being worked on, and where its proposals are kept."""

    film_id: str
    db_path: str
    manifest: Path
    masks_dir: Path

    @property
    def folder(self) -> Path:
        return ROOT / "intermediate" / "color_proposals" / safe_stem(f"{self.film_id}.x")

    @property
    def file(self) -> Path:
        return self.folder / "proposals.json"


# --- the film and its files --------------------------------------------------------------


def workspace(settings: Mapping[str, Any], manifest: str = "", film_id: str = "") -> Workspace:
    colour = settings.get("colour") or {}
    listed = manifest or str((settings.get("references") or {}).get("manifest") or colour.get("manifest") or "")
    path = resolve(listed) if listed.strip() else Path()
    if not path.is_file():
        raise ValueError("There is no shot list yet. Find the shots first.")
    context = resolve_color_bible_context(dict(settings), ROOT, stage="colour", explicit_film_id=film_id)
    source = str((settings.get("global") or {}).get("source") or "")
    film = context["film_id"] or safe_stem(source or path.name)
    return Workspace(film, str(context["db_path"]), path, resolve(str(colour.get("masks_dir") or "intermediate/shot_masks")))


def load(space: Workspace) -> Autofill:
    if not space.file.is_file():
        return Autofill()
    data = json.loads(space.file.read_text(encoding="utf-8"))
    return Autofill(
        [Proposal(**{**item, "shots": [ProposalShot(**shot) for shot in item["shots"]]}) for item in data["proposals"]],
        [MaskJob(**item) for item in data["jobs"]], data["notes"], data["updated_at"], data.get("labels", ""), data.get("seen", []),
    )


def save(space: Workspace, content: Autofill) -> None:
    content.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    replace_file(space.file, json.dumps(asdict(content), indent=1) + "\n")


@contextmanager
def _editing(space: Workspace) -> Iterator[Autofill]:
    """One read-change-write at a time: the page and the background job both write the proposals."""
    space.folder.mkdir(parents=True, exist_ok=True)
    with (space.folder / ".lock").open("a+b") as handle:
        while True:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.05)
        try:
            content = load(space)
            yield content
            save(space, content)
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def film_stills(space: Workspace, spans: Mapping[int, ShotSpan]) -> dict[int, ShotStill]:
    """The still of every enabled shot that is coloured already."""
    from .references import reference_items

    stills: dict[int, ShotStill] = {}
    for number, row in enumerate(read_manifest(space.manifest)):
        span = spans.get(number)
        first = next(iter(reference_items(row)), {})
        grey, colour = (str(first.get(key) or "") for key in ("source_reference", "color_reference"))
        if span and grey and colour and resolve(grey).is_file() and resolve(colour).is_file():
            stills[number] = ShotStill(number, resolve(grey), resolve(colour), span.start, span.count)
    return stills


def _read(path: Path | str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    picture = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if picture is None:
        raise ValueError(f"Could not read the picture {path}")
    return picture


def _write(path: Path, picture: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, picture)
    if not ok:
        raise ValueError(f"Could not write the picture {path}")
    replace_file(path, data.tobytes())
    return path


# --- where objects come from ---------------------------------------------------------------


def _entry_names(service: ColorBibleService, film_id: str) -> dict[str, str]:
    names = {item.object_id: item.name for item in service.list_objects(film_id)}
    names |= {item.character_id: item.name for item in service.list_characters(film_id)}
    return names | {item.location_id: item.set_name for item in service.list_locations(film_id)}


def masks_of_shots(space: Workspace, stills: Mapping[int, ShotStill], spans: Mapping[int, ShotSpan]) -> Iterator[Region]:
    with ColorBibleService(db_path=space.db_path) as service:
        known = _entry_names(service, space.film_id)
    for number in stills:
        path = find_shot_mask_archive_candidates(space.masks_dir, number, film_id=space.film_id)
        if path is None:
            continue
        archive = ShotMaskArchive.load_npz(path)
        if archive.frame_count != spans[number].count:
            continue
        for item in archive.objects:
            mask = archive.get_mask(spans[number].local_frame(None), item.obj_id)
            if mask is None:
                continue
            if item.entity_id in known:
                yield Region(number, PackedMask(mask), item.name, "shot mask", item.entity_type, item.entity_id, item.variant_id)
            else:  # nobody's mask, or that of an entry that was deleted
                yield Region(number, PackedMask(mask), item.name, "shot mask")


def drawn_objects(space: Workspace, stills: Mapping[int, ShotStill]) -> Iterator[Region]:
    by_start = {still.start: number for number, still in stills.items()}
    for path in sorted((space.folder / "drawn").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        number = by_start.get(item["start_frame"])
        if number is not None and path.with_suffix(".png").is_file():
            yield Region(number, PackedMask(_read(path.with_suffix(".png"), cv2.IMREAD_GRAYSCALE)), item["name"], "drawn")


def approved_entries(space: Workspace, stills: Mapping[int, ShotStill]) -> Iterator[Region]:
    """Entries with a masked reference still of this film: look for them in further shots."""
    pictures = {path: number for number, still in stills.items() for path in (still.grey, still.colour)}
    with ColorBibleService(db_path=space.db_path) as service:
        names = _entry_names(service, space.film_id)
        for ref in service.list_approved_references(space.film_id):
            number = pictures.get(resolve(ref.source_keyframe_path))
            if number is None or not ref.mask_uri or not resolve(ref.mask_uri).is_file() or ref.entity_id not in names:
                continue
            mask = _read(resolve(ref.mask_uri), cv2.IMREAD_GRAYSCALE)
            yield Region(number, PackedMask(mask), names[ref.entity_id], "entry", ref.entity_type, ref.entity_id, ref.variant_id or "")


_RECOGNITION = 4  # raise it when the way objects are found changes, so that kept results are made again


Recogniser = Callable[[list[dict[str, Any]], str], None]


def _kept_for(space: Workspace, still: ShotStill, asked: Any) -> Path:
    """The file that keeps what a model answered about a still. Another picture or another question has another file."""
    question = hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:8]
    return space.folder / "recognised" / f"{hashlib.sha256(still.grey.read_bytes()).hexdigest()[:16]}_{question}.json"


def things_shown(space: Workspace, stills: Mapping[int, ShotStill], recognise: Recogniser) -> list[Thing]:
    """What the film shows, from a description of each still. Descriptions are kept as well."""
    files = {number: _kept_for(space, still, "describe") for number, still in stills.items()}
    missing = {path: str(stills[number].colour) for number, path in files.items() if not path.is_file()}
    if missing:
        recognise([{"image": image, "output": str(path)} for path, image in missing.items()], "describe")
    return things_in_film({number: json.loads(path.read_text(encoding="utf-8")) for number, path in files.items() if path.is_file()})


def words_for_stills(labels: Iterable[str], seen: Iterable[Thing], stills: Iterable[int]) -> dict[int, list[str]]:
    """What to look for in each still. Asked for something that a still does not show, the model marks something else,
    so a thing that the film shows is looked for only in the stills whose description names it."""
    asked = {label.casefold(): label for label in labels}
    shown = {thing.word: thing for thing in seen}
    everywhere = [label for key, label in asked.items() if key != WHAT_THE_FILM_SHOWS and not key.startswith("-") and key not in shown]
    itself = WHAT_THE_FILM_SHOWS in asked
    somewhere = [thing for word, thing in shown.items() if word in asked or itself and thing.chosen and f"-{word}" not in asked]
    return {number: everywhere + [thing.word for thing in somewhere if number in thing.stills] for number in stills}


def recognised_objects(
    space: Workspace, stills: Mapping[int, ShotStill], words: Mapping[int, list[str]], recognise: Recogniser,
) -> Iterator[Region]:
    """Let a model mark objects in each still. Results are kept, so a second run only does new stills."""
    lists = {number: _kept_for(space, still, [_RECOGNITION, words[number]]) for number, still in stills.items() if words[number]}
    # In colour the model finds somewhat more people than in grey.
    missing = {path: number for number, path in lists.items() if not path.is_file()}
    if missing:
        recognise([{"image": str(stills[number].colour), "output": str(path), "words": words[number]} for path, number in missing.items()], "")
    for number, path in lists.items():
        for item in json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []:
            yield Region(number, PackedMask(_read(path.with_name(item["file"]), cv2.IMREAD_GRAYSCALE)), item["label"], "recognised")


def installed_recogniser(settings: Mapping[str, Any], say: Callable[[str], None] = print) -> Recogniser | None:
    from .image_segmenters import DEFAULT_IMAGE_SEGMENTER_REGISTRY, find_objects_in_stills

    if not DEFAULT_IMAGE_SEGMENTER_REGISTRY.availability_info("florence2", settings=settings)["available"]:
        say("No object recognition is installed (Florence-2). Only masks and drawings that exist already are used.")
        return None
    return lambda jobs, step: find_objects_in_stills(jobs, (), settings=settings, step=step)


def installed_tracker(settings: Mapping[str, Any]) -> Callable[..., Path] | None:
    from .commercial_policy import CommercialPolicyError
    from .sam2_tracker import run_shot_tracking_pipeline
    from .video_segmenters import DEFAULT_SEGMENTER_REGISTRY

    try:
        DEFAULT_SEGMENTER_REGISTRY.check_policy("sam21", settings=settings)
    except CommercialPolicyError:
        return None
    if not DEFAULT_SEGMENTER_REGISTRY.availability_info("sam21", settings=settings)["available"]:
        return None
    return lambda **call: run_shot_tracking_pipeline(**call, segmenter="sam21", settings=settings, compliance_output_dir=ROOT / "output")


# --- from single objects to proposals -------------------------------------------------------


def region_colour(still: ShotStill, mask: np.ndarray) -> tuple[float, float, float] | None:
    """Median colour of an object, away from its edge, where the neighbour's colour runs in."""
    picture = _read(still.colour)
    height, width = mask.shape
    picture = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
    inside = (mask > 0).astype(np.uint8)
    inner = cv2.erode(inside, np.ones((2 * max(1, width // 320) + 1,) * 2, np.uint8))
    chosen = inner if inner.sum() >= 50 else inside
    lab = srgb_to_lab(picture[chosen > 0][:, ::-1])
    # Black folds and burnt-out highlights carry no colour of their own.
    clear = lab[(lab[:, 0] > 8) & (lab[:, 0] < 97)]
    lab = clear if len(clear) >= 20 else lab
    return tuple(float(value) for value in np.median(lab, axis=0)) if len(lab) else None


def _overlap(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        second = cv2.resize(second, first.shape[::-1], interpolation=cv2.INTER_NEAREST)
    a, b = first > 0, second > 0
    return float((a & b).sum() / max(1, (a | b).sum()))


def _same_thing(first: Region, second: Region) -> bool:
    if first.entity_id and second.entity_id:
        return (first.entity_id, first.variant_id) == (second.entity_id, second.variant_id)
    return first.label.strip().casefold() == second.label.strip().casefold()


def group_regions(
    regions: list[Region], stills: Mapping[int, ShotStill], matcher: StillMatcher, progress: Callable[[int, int], None] = lambda *_: None,
) -> list[list[Region]]:
    """Collect the shots of each object, and find it in neighbouring shots where nothing marked it."""
    order = {"entry": 0, "shot mask": 1, "drawn": 2, "recognised": 3}
    waiting = sorted(regions, key=lambda item: (order.get(item.source, 9), item.shot))
    groups: list[list[Region]] = []
    done: set[int] = set()
    for index, seed in enumerate(waiting):
        progress(index, len(waiting))
        if index in done:
            continue
        done.add(index)
        group = [seed]
        groups.append(group)
        if seed.entity_id:
            for other, item in enumerate(waiting):
                if other not in done and _same_thing(seed, item) and item.entity_id and item.shot not in {member.shot for member in group}:
                    group.append(item)
                    done.add(other)
        frontier = list(group)
        asked: set[int] = {member.shot for member in group}
        while frontier:
            member = frontier.pop(0)
            member_mask = member.mask
            for number in sorted(stills, key=lambda item: abs(item - member.shot)):
                if abs(number - member.shot) > NEIGHBOURS or number in asked:
                    continue
                found = matcher.find(stills[member.shot].grey, member_mask, stills[number].grey)
                if found is None or found.likeness < POSSIBLE:
                    continue
                asked.add(number)
                own = next((
                    (other, item) for other, item in enumerate(waiting)
                    if other not in done and item.shot == number and _same_thing(seed, item) and _overlap(item.mask, found.mask) > 0.4
                ), None)
                if own is not None:
                    done.add(own[0])
                    member_there = own[1]
                else:
                    member_there = replace(
                        seed, shot=number, packed=PackedMask(found.mask), source="found again", likeness=min(member.likeness, found.likeness),
                    )
                group.append(member_there)
                if member_there.likeness >= SURE:
                    frontier.append(member_there)
    return groups


def build_proposals(
    space: Workspace, regions: Iterable[Region], stills: Mapping[int, ShotStill], matcher: StillMatcher | None = None,
    progress: Callable[[int, int], None] = lambda *_: None,
) -> list[Proposal]:
    usable: list[Region] = []
    for item in regions:
        share = float((item.mask > 0).mean())
        if item.shot in stills and _SMALLEST <= share <= _LARGEST:
            usable.append(item)
    result = []
    for group in group_regions(usable, stills, matcher or StillMatcher(), progress):
        members = []
        for item in group:
            colour = region_colour(stills[item.shot], item.mask)
            if colour is not None:
                members.append(replace(item, lab=colour))
        if members:
            result.append(_proposal(space, sorted(members, key=lambda item: item.shot), stills))
    return sorted(result, key=lambda item: item.weight * (1 + item.difference / 5), reverse=True)


def _proposal(space: Workspace, members: list[Region], stills: Mapping[int, ShotStill]) -> Proposal:
    chroma = np.array([member.lab[1:] for member in members])
    weight = np.array([float((member.mask > 0).mean()) * stills[member.shot].frames for member in members])
    sure = np.array([member.likeness >= SURE for member in members])
    distance = np.linalg.norm(chroma[:, None] - chroma[None], axis=2)
    # A colour that one of the shots really has, not an average that is in none of them.
    trusted = weight * sure if (weight * sure).any() else weight
    best = int(np.argmin(np.where(sure, distance @ trusted, np.inf) if sure.any() else distance @ trusted))
    identifier = uuid.uuid4().hex[:10]
    shots = []
    for member in members:
        still = stills[member.shot]
        name = f"{identifier}_{member.shot:04d}"
        mask = _write(space.folder / "masks" / f"{name}.png", (member.mask > 0).astype(np.uint8) * 255)
        crop = _write(space.folder / "crops" / f"{name}.jpg", _crop(still.colour, member.mask))
        shots.append(ProposalShot(
            member.shot, still.start, rel(mask), rel(still.colour), rel(crop), [round(value, 2) for value in member.lab],
            _hex(member.lab), member.source, member.likeness >= SURE,
        ))
    seed = next((member for member in members if member.entity_id), members[0])
    return Proposal(
        identifier, seed.label, shots, members[best].shot, round(float(distance[best][sure].max()) if sure.any() else 0.0, 1),
        round(float(trusted.sum()), 4), seed.entity_type, seed.entity_id, seed.variant_id, name=seed.label if seed.source != "recognised" else "",
    )


def _hex(lab: Iterable[float]) -> str:
    picture = cv2.cvtColor(np.float32([[list(lab)]]), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(f"{round(float(np.clip(value, 0, 1)) * 255):02x}" for value in picture)


def _crop(still: Path, mask: np.ndarray) -> np.ndarray:
    """The object with some of its surroundings; an outline shows what is meant."""
    picture = _read(still)
    mask = cv2.resize((mask > 0).astype(np.uint8), picture.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    rows, columns = np.nonzero(mask)
    margin = max(12, int(0.15 * max(np.ptp(rows), np.ptp(columns))))
    top, left = max(0, rows.min() - margin), max(0, columns.min() - margin)
    window = np.s_[top:rows.max() + margin, left:columns.max() + margin]
    part = np.where(mask[window][..., None] > 0, picture[window], (picture[window] * 0.45).astype(np.uint8))
    scale = min(1.0, 480 / max(part.shape[:2]))
    size = (max(1, round(part.shape[1] * scale)), max(1, round(part.shape[0] * scale)))
    outline, _ = cv2.findContours(cv2.resize(mask[window], size, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(cv2.resize(part, size, interpolation=cv2.INTER_AREA), outline, -1, (240, 240, 240), 2, cv2.LINE_AA)


def _is_known(old: Proposal, new: Proposal, space: Workspace) -> bool:
    earlier = {shot.start_frame: shot for shot in old.shots}
    for shot in new.shots:
        same = earlier.get(shot.start_frame)
        if same and resolve(same.mask).is_file() and _overlap(_read(resolve(same.mask), 0), _read(resolve(shot.mask), 0)) > 0.5:
            return True
    return False


def find_objects(
    settings: Mapping[str, Any], *, labels: Iterable[str] = (), recognise: Recogniser | None = None,
    drawn_only: str = "", manifest: str = "", say: Callable[[str], None] = print,
) -> Autofill:
    """Search the film and store what was found. Decisions made before stay as they are."""
    space = workspace(settings, manifest)
    spans = shot_spans(space.manifest)
    stills = film_stills(space, spans)
    notes = []
    if not spans:
        raise ValueError("The film of this shot list was not found, or every shot is switched off.")
    if not stills:
        raise ValueError("No shot has a coloured still yet. Colour the stills first, then fill the Color Bible.")
    if len(stills) < len(spans):
        notes.append(f"{len(spans) - len(stills)} of {len(spans)} shots have no coloured still yet and were left out.")
    with ColorBibleService(db_path=space.db_path) as service:
        service.sync_manifest(space.film_id, space.manifest)
        assigned: dict[tuple[str, str], set[int]] = {}
        for item in service.list_assignments(space.film_id):
            key = (item.entity_id, item.variant_id or "")
            assigned.setdefault(key, set()).update(range(item.valid_shot_range_start, item.valid_shot_range_end + 1))
    looked_for: tuple[str, list[Thing]] | None = None
    regions = list(drawn_objects(space, stills))
    if drawn_only:
        regions = [item for item in regions if item.label == drawn_only]
    else:
        regions += [*masks_of_shots(space, stills, spans), *approved_entries(space, stills)]
        wanted = [label for label in dict.fromkeys(part.strip() for part in labels) if label]
        if recognise is not None and wanted:
            say(f"Look at what {len(stills)} still(s) show")
            looked_for = ", ".join(wanted), things_shown(space, stills, recognise)
            words = words_for_stills(wanted, looked_for[1], stills)
            say(f"Look for {', '.join(dict.fromkeys(word for listed in words.values() for word in listed))} in {len(stills)} still(s)")
            regions += recognised_objects(space, stills, words, recognise)
    say(f"{len(regions)} marked object(s); looking for them in the other shots")
    new = build_proposals(
        space, regions, stills, progress=lambda index, count: say(f"Object {index + 1}/{count}"),
    )
    with_open_question = []
    for item in new:
        shots = [shot for shot in item.shots if shot.shot not in assigned.get((item.entity_id, item.variant_id), set())]
        if item.entity_id and not shots:
            continue  # nothing new about an entry that is already in the Color Bible
        if item.entity_id:
            item.shots = shots
        with_open_question.append(item)
    return _store_found(space, with_open_question, notes, bool(drawn_only), looked_for)


def _store_found(
    space: Workspace, new: list[Proposal], notes: list[str], keep_open: bool, looked_for: tuple[str, list[Thing]] | None,
) -> Autofill:
    with _editing(space) as content:
        decided = [item for item in content.proposals if item.status != "open"]
        kept = [item for item in content.proposals if item.status == "open" and keep_open and not any(_is_known(item, other, space) for other in new)]
        fresh = [item for item in new if item.entity_id or not any(_is_known(item, old, space) for old in decided)]
        content.proposals = [*fresh, *kept, *decided]
        content.notes = notes
        if looked_for:
            content.labels, content.seen = looked_for[0], [asdict(thing) for thing in looked_for[1]]
        _drop_unused_pictures(space, content)
    return content


def _drop_unused_pictures(space: Workspace, content: Autofill) -> None:
    used = {resolve(path) for item in content.proposals for shot in item.shots for path in (shot.mask, shot.crop)}
    used |= {resolve(job.mask) for job in content.jobs}
    with ColorBibleService(db_path=space.db_path) as service:
        used |= {resolve(ref.mask_uri) for ref in service.list_references(space.film_id) if ref.mask_uri}
    for name in ("masks", "crops"):
        for path in (space.folder / name).glob("*.*"):
            if path not in used:
                path.unlink()


# --- what a person does -----------------------------------------------------------------------


def draw_object(settings: Mapping[str, Any], shot: int, name: str, png: bytes, manifest: str = "") -> str:
    """Keep an object that was drawn on a shot's still."""
    name = " ".join(name.split())
    if not name:
        raise ValueError("Give the object a name, for example 'Red jacket'.")
    space = workspace(settings, manifest)
    span = shot_spans(space.manifest).get(shot)
    if span is None:
        raise ValueError(f"Shot {shot + 1} is not in the shot list or is switched off.")
    picture = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise ValueError("The drawing could not be read.")
    mask = picture[..., 3] if picture.ndim == 3 and picture.shape[2] == 4 else picture if picture.ndim == 2 else picture.max(axis=2)
    if not _SMALLEST <= float((mask > 127).mean()) <= _LARGEST:
        raise ValueError("Paint over the whole object, but only the object.")
    stem = f"{span.start:07d}_{hashlib.sha256(name.casefold().encode()).hexdigest()[:8]}"
    path = _write(space.folder / "drawn" / f"{stem}.png", (mask > 127).astype(np.uint8) * 255)
    replace_file(path.with_suffix(".json"), json.dumps({"start_frame": span.start, "name": name}) + "\n")
    return name


def _decided_colours(service: ColorBibleService, films: Iterable[Any]) -> list[dict[str, str]]:
    """The objects of these films by name, each with the colour that was decided last."""
    found: dict[str, dict[str, str]] = {}
    for film in films:
        names = {item.object_id: item.name.strip() for item in service.list_objects(film.film_id)}
        for ref in service.list_approved_references(film.film_id):
            name = names.get(ref.entity_id, "")
            if not name or not resolve(ref.source_keyframe_path).is_file():
                continue
            stats = json.loads(ref.lab_stats_json)
            middle = [stats[axis][len(stats[axis]) // 2] for axis in ("L", "a", "b")]
            known = found.get(name.casefold())
            if known is None or known["at"] < ref.created_at:
                found[name.casefold()] = {"ref": ref.ref_id, "name": name, "film": film.title, "colour": _hex(middle), "at": ref.created_at}
    return sorted(found.values(), key=lambda item: item["name"].casefold())


def colours_of_other_films(space: Workspace, service: ColorBibleService) -> list[dict[str, str]]:
    """Objects decided in other films and scenes, so that a jacket has one colour in all of them."""
    return _decided_colours(service, [film for film in service.list_films() if film.film_id != space.film_id])


def decided_here(space: Workspace, service: ColorBibleService, proposals: Iterable[Proposal]) -> list[dict[str, Any]]:
    """Objects decided in this film, with a picture: the same coat from another side is told by a look at it."""
    used: dict[str, list[ProposalShot]] = {}
    kinds: dict[str, set[str]] = {}
    for item in proposals:
        if item.status == "accepted":
            kinds.setdefault(item.name.strip().casefold(), set()).add(item.label.strip().casefold())
            shots = sorted((shot for shot in item.shots if shot.ticked), key=lambda shot: shot.shot != item.best_shot)
            used.setdefault(item.name.strip().casefold(), []).extend(shots)
    result = []
    for item in _decided_colours(service, [film for film in service.list_films() if film.film_id == space.film_id]):
        shots = used.get(item["name"].casefold(), [])
        result.append({
            "name": item["name"], "colour": item["colour"], "picture": shots[0].crop if shots else "", "shots": sorted({shot.shot for shot in shots}),
            "kinds": sorted(kinds.get(item["name"].casefold(), set())),
        })
    return result


def decide(
    settings: Mapping[str, Any], proposal_id: str, action: str, *, name: str = "", shots: Iterable[int] | None = None,
    colour_shot: int | None = None, colour: str = "", colour_from: str = "", manifest: str = "",
) -> Autofill:
    """Accept a proposal, reject it, or take either back. Accepting writes entry, colour and shots in one go."""
    space = workspace(settings, manifest)
    with _editing(space) as content:
        proposal = next((item for item in content.proposals if item.id == proposal_id), None)
        if proposal is None:
            raise ValueError("This proposal no longer exists. Reload the page.")
        if action == "accept" and proposal.status != "accepted":
            numbers = {item.shot for item in proposal.shots if item.ticked} if shots is None else {int(item) for item in shots}
            _accept(space, content, proposal, " ".join((name or proposal.name).split()), numbers, colour_shot, colour, colour_from)
        elif action == "reject" and proposal.status == "open":
            proposal.status = "rejected"
        elif action == "reopen" and proposal.status != "open":
            if proposal.status == "accepted":
                _take_back(space, content, proposal)
            proposal.status = "open"
        else:
            raise ValueError(f"'{action}' is not possible for a proposal that is {proposal.status}.")
    return content


def _accept(
    space: Workspace, content: Autofill, proposal: Proposal, name: str, numbers: set[int], colour_shot: int | None, colour: str,
    colour_from: str = "",
) -> None:
    chosen = [item for item in proposal.shots if item.shot in numbers]
    if not name:
        raise ValueError("Give the object a name, for example 'Red jacket'.")
    if not chosen:
        raise ValueError("Tick at least one shot.")
    spans = shot_spans(space.manifest)
    for item in chosen:
        if item.shot not in spans or spans[item.shot].start != item.start_frame:
            raise ValueError("The shot list has changed since these proposals were made. Search again.")
    base = next((item for item in proposal.shots if item.shot == (proposal.best_shot if colour_shot is None else colour_shot)), chosen[0])
    keyframe, mask = resolve(base.still), resolve(base.mask)
    if colour:
        code = colour.strip().lstrip("#").lower()
        if len(code) != 6 or any(sign not in "0123456789abcdef" for sign in code):
            raise ValueError(f"'{colour}' is not a colour like #a03020.")
        plain = np.full((32, 32, 3), [int(code[index:index + 2], 16) for index in (4, 2, 0)], dtype=np.uint8)
        keyframe, mask = _write(space.folder / "colours" / f"{code}.png", plain), None
    written = []
    with ColorBibleService(db_path=space.db_path) as service:
        source_shot = canonical_shot_id(space.film_id, base.shot)
        if colour_from:
            other = service.get_reference(colour_from)
            if other is None or not resolve(other.source_keyframe_path).is_file():
                raise ValueError("The colour of the other film is no longer there. Pick a colour.")
            keyframe, mask, source_shot = resolve(other.source_keyframe_path), resolve(other.mask_uri) if other.mask_uri else None, None
        entity_id, entity_type = proposal.entity_id, proposal.entity_type
        if not entity_id:
            known = next((item for item in service.list_objects(space.film_id) if item.name.strip().casefold() == name.casefold()), None)
            entity_id, entity_type = (known or service.create_object(space.film_id, "other", name)).object_id, "object"
            written.append(entity_id)
            has_colour = known is not None and bool(service.list_references(space.film_id, entity_type="object", entity_id=entity_id))
        else:
            has_colour = True
        # An entry keeps its colour when only further shots are added to it, unless one was picked.
        if not has_colour or colour or colour_from or colour_shot is not None:
            ref = service.register_reference_image(
                space.film_id, entity_type, entity_id, keyframe_path=keyframe, mask_uri=mask,
                variant_id=proposal.variant_id or None, source_shot_id=source_shot,
                auto_approve=True, approved_by="colorist",
            )
            written.append(ref.ref_id)
        taken = {
            number for item in service.list_assignments(space.film_id)
            if item.entity_id == entity_id and (item.variant_id or "") == proposal.variant_id and item.approval_status == "approved"
            for number in range(item.valid_shot_range_start, item.valid_shot_range_end + 1)
        }
        written += [item.assignment_id for item in service.assign_entity_ranges(
            space.film_id, entity_type, entity_id, _ranges({item.shot for item in chosen} - taken),
            variant_id=proposal.variant_id or None, provenance="autofill",
        )]
    for item in chosen:
        if item.source == "shot mask" and _link_mask(space, item.shot, proposal.label, name, entity_type, entity_id, proposal.variant_id):
            continue
        content.jobs = [job for job in content.jobs if (job.shot, job.entity_id, job.variant_id) != (item.shot, entity_id, proposal.variant_id)]
        content.jobs.append(MaskJob(item.shot, item.start_frame, item.mask, name, entity_type, entity_id, proposal.variant_id))
    for item in proposal.shots:
        item.ticked = item.shot in numbers
    proposal.status, proposal.name, proposal.entity_id, proposal.entity_type = "accepted", name, entity_id, entity_type
    proposal.written = written


def _take_back(space: Workspace, content: Autofill, proposal: Proposal) -> None:
    """Remove what accepting this proposal wrote, and the entry itself once nothing else uses it."""
    entity_id = proposal.entity_id
    created = entity_id in proposal.written
    with ColorBibleService(db_path=space.db_path) as service:
        for item in proposal.written:
            if item != entity_id:
                service.delete_assignment(item)
                service.delete_reference(item)
        used = any(item.entity_id == entity_id for item in service.list_assignments(space.film_id))
        used = used or bool(service.list_references(space.film_id, entity_type=proposal.entity_type, entity_id=entity_id))
        if created and not used:
            service.delete_object(entity_id)
    shots = {item.start_frame for item in proposal.shots}
    content.jobs = [job for job in content.jobs if job.entity_id != entity_id or job.start_frame not in shots]
    proposal.written = []
    if created:
        proposal.entity_id = ""


def _ranges(numbers: Iterable[int]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for number in sorted(numbers):
        if result and result[-1][1] == number - 1:
            result[-1] = (result[-1][0], number)
        else:
            result.append((number, number))
    return result


def _link_mask(space: Workspace, shot: int, label: str, name: str, entity_type: str, entity_id: str, variant_id: str) -> bool:
    """The shot already has this mask: only say whose it is."""
    path = find_shot_mask_archive_candidates(space.masks_dir, shot, film_id=space.film_id)
    if path is None:
        return False
    archive = ShotMaskArchive.load_npz(path)
    for item in sorted(archive.objects, key=lambda item: item.entity_id != entity_id):
        if item.entity_id == entity_id or item.name.strip().casefold() == label.strip().casefold():
            archive.add_object(MaskObjectMetadata(item.obj_id, name, entity_type, entity_id, variant_id))
            partial = path.with_name(f".{path.name}.linking.npz")
            archive.save_npz(partial)
            partial.replace(path)
            return True
    return False


# --- masks for whole shots ----------------------------------------------------------------------


def _shot_frames(clip: Path, width: int, height: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(clip))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return frames
            frames.append(cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()


def make_masks(settings: Mapping[str, Any], *, manifest: str = "", track: Callable[..., Path] | None = None, say: Callable[[str], None] = print) -> int:
    """Carry every accepted object through its shot. Returns how many could not be done."""
    space = workspace(settings, manifest)
    failed, tried = 0, []
    while True:
        # Read again each time: more objects may have been accepted meanwhile.
        waiting = [job for job in load(space).jobs if replace(job, error="") not in tried]
        if not waiting:
            break
        job = waiting[0]
        tried.append(replace(job, error=""))
        say(f"Mask {len(tried)}/{len(tried) + len(waiting) - 1}: {job.name} in shot {job.shot + 1}")
        span = shot_spans(space.manifest).get(job.shot)
        error = ""
        try:
            if span is None or span.start != job.start_frame:
                raise ValueError("The shot list has changed; search again.")
            _mask_shot(space, span, job, track)
        except Exception as exc:  # one shot that fails must not cost the others their masks
            failed, error = failed + 1, str(exc) or type(exc).__name__
            say(f"  Not possible: {error}")
        _finish_job(space, job, error)
    return failed


def _finish_job(space: Workspace, job: MaskJob, error: str) -> None:
    with _editing(space) as content:
        remaining = [item for item in content.jobs if replace(item, error="") != replace(job, error="")]
        content.jobs = [*remaining, replace(job, error=error)] if error else remaining


def _mask_shot(space: Workspace, span: ShotSpan, job: MaskJob, track: Callable[..., Path] | None) -> None:
    seed = _read(resolve(job.mask), cv2.IMREAD_GRAYSCALE)
    target = space.masks_dir / f"{canonical_shot_id(space.film_id, job.shot)}.masks.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    owner = MaskObjectMetadata(1, job.name, job.entity_type, job.entity_id, job.variant_id)
    with shot_clip(span) as clip:
        if track is not None:
            tracked = target.with_name(f".{target.name}.tracked.masks.npz")
            try:
                prompt = {"frame_idx": span.local_frame(None), "mask": seed, "name": job.name, "entity_type": job.entity_type,
                          "entity_id": job.entity_id, "variant_id": job.variant_id}
                track(shot_id=canonical_shot_id(space.film_id, job.shot), frames=clip, prompts={1: prompt}, output_npz_path=tracked)
                archive = ShotMaskArchive.load_npz(tracked)
            finally:
                tracked.unlink(missing_ok=True)
        else:
            height, width = seed.shape
            scale = min(1.0, 960 / width)
            width, height = round(width * scale), round(height * scale)
            masks = script("osi_masked_lab").carry_mask(_shot_frames(clip, width, height), span.local_frame(None), seed)
            archive = ShotMaskArchive(canonical_shot_id(space.film_id, job.shot), len(masks), height, width, [owner])
            for number, mask in enumerate(masks):
                if mask.any():
                    archive.set_mask(number, 1, mask)
    if archive.frame_count != span.count:
        raise RuntimeError(f"Read {archive.frame_count} of {span.count} frames of the shot.")
    add_to_archive(target, archive)

