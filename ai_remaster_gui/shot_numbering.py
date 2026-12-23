"""Keep what belongs to a shot with it when shots are split, merged or moved.

Masks, Color Bible entries and edited stills are filed under the number of their shot. Without
this, splitting shot 3 hands everything of shot 5 to the shot before it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from .color_bible_context import canonical_shot_id, resolve_color_bible_context
from .config import ROOT
from .manifests import manifest_edit
from .paths import resolve
from .references import reference_edit_dir
from .rle_masks import MaskObjectMetadata, ShotMaskArchive
from .shot_masks import ShotSpan, _same_object, shot_spans


@manifest_edit
def edit_shots(
    settings: Mapping[str, Any], manifest_text: str, change: Callable[[], dict[str, Any]],
    *, split: int | None = None, merged: int | None = None,
) -> dict[str, Any]:
    """Run ``change`` on the shot list, then move masks and entries along.

    ``split`` is the shot that becomes two, ``merged`` the shot that takes in the next one.
    """
    manifest = resolve(manifest_text)
    context = resolve_color_bible_context(dict(settings), ROOT, stage="colour")
    film_id = context["film_id"]
    masks_dir = resolve(str((settings.get("colour") or {}).get("masks_dir") or "intermediate/shot_masks"))
    has_masks = masks_dir.is_dir() and any(path.name.endswith(".masks.npz") for path in masks_dir.iterdir())
    before = shot_spans(manifest) if has_masks else {}
    result = change()
    if before:
        _move_masks(masks_dir, film_id, before, shot_spans(manifest))
    if split is None and merged is None:
        return result

    def first(number: int) -> int:
        if split is not None:
            return number + (number > split)
        return number - (number > merged)

    def last(number: int) -> int:
        return number + 1 if split is not None and number == split else first(number)

    if film_id and Path(context["db_path"]).is_file():
        _move_entries(context["db_path"], film_id, manifest, first, last)
    _move_edit_folders(manifest_text, first, gone=None if merged is None else merged + 1)
    return result


def _mask_name(film_id: str, number: int) -> str:
    return f"{canonical_shot_id(film_id, number)}.masks.npz"


def _move_masks(folder: Path, film_id: str, before: dict[int, ShotSpan], after: dict[int, ShotSpan]) -> None:
    """Give every shot the masks of the film frames it now covers."""
    old = {number: folder / _mask_name(film_id, number) for number in before}
    old = {number: path for number, path in old.items() if path.is_file()}
    frames = {number: (span.start, span.count) for number, span in before.items()}
    new = {number: (span.start, span.count) for number, span in after.items()}
    if all(new.get(number) == frames[number] for number in old):
        return
    archives: dict[int, ShotMaskArchive] = {}
    for number, path in old.items():
        archive = ShotMaskArchive.load_npz(path)
        # Masks made for another length are of an older shot list; they fit no frame here.
        if archive.frame_count == frames[number][1]:
            archives[number] = archive
    results: dict[int, ShotMaskArchive] = {}
    for number, (start, count) in new.items():
        joined: ShotMaskArchive | None = None
        for source, archive in archives.items():
            offset = start - frames[source][0]
            overlap = range(max(0, -offset), min(count, archive.frame_count - offset))
            if not overlap:
                continue
            if joined is None:
                joined = ShotMaskArchive(archive.shot_id, count, archive.height, archive.width, [])
            if (joined.height, joined.width) == (archive.height, archive.width):
                _copy_masks(archive, joined, overlap, offset)
        if joined is not None and joined.stored_mask_count():
            results[number] = joined
    partials = {}
    for number, archive in results.items():
        partials[number] = folder / f".{number}.moving.npz"
        archive.save_npz(partials[number])
    for number in archives:
        old[number].unlink()
    for number, partial in partials.items():
        partial.replace(folder / _mask_name(film_id, number))


def _copy_masks(source: ShotMaskArchive, target: ShotMaskArchive, frames: range, offset: int) -> None:
    for item in source.objects:
        known: MaskObjectMetadata | None = next((other for other in target.objects if _same_object(item, other)), None)
        if known is None:
            known = replace(item, obj_id=max((other.obj_id for other in target.objects), default=0) + 1)
            target.add_object(known)
        for frame in frames:
            mask = source.get_mask(frame + offset, item.obj_id)
            if mask is not None and not target.has_mask(frame, known.obj_id):
                target.set_mask(frame, known.obj_id, mask)


def _move_entries(db_path: str, film_id: str, manifest: Path, first: Callable[[int], int], last: Callable[[int], int]) -> None:
    from .color_bible_service import ColorBibleService

    with ColorBibleService(db_path=db_path) as service:
        for item in service.list_assignments(film_id):
            start, end = first(item.valid_shot_range_start), last(item.valid_shot_range_end)
            if (start, end) != (item.valid_shot_range_start, item.valid_shot_range_end):
                service.repo.upsert_assignment(replace(item, valid_shot_range_start=start, valid_shot_range_end=max(start, end)))
        numbers = {shot.shot_id: shot.shot_index for shot in service.list_shots(film_id)}
        moved = [ref for ref in service.list_references(film_id) if ref.source_shot_id in numbers]
        if numbers:
            highest = last(max(numbers.values()))
            service.sync_manifest(film_id, manifest)
            for ref in moved:
                target = canonical_shot_id(film_id, first(numbers[str(ref.source_shot_id)]))
                if target != ref.source_shot_id and service.get_shot(target):
                    service.repo.upsert_reference(replace(ref, source_shot_id=target))
            for shot_id, number in numbers.items():
                if number > highest:
                    service.delete_shot(shot_id)


def _move_edit_folders(manifest_text: str, renumber: Callable[[int], int], gone: int | None) -> None:
    """The undo history of each still. The history of a shot that no longer exists is kept aside."""
    base = reference_edit_dir(manifest_text, 0).parent
    if not base.is_dir():
        return
    moves = []
    for folder in base.glob("shot_[0-9][0-9][0-9][0-9]*"):
        number, rest = int(folder.name[5:9]), folder.name[9:]
        if number == gone:
            target = base / f"merged_{folder.name}"
            suffix = 2
            while target.exists():
                target = base / f"merged_{folder.name}_{suffix}"
                suffix += 1
        elif renumber(number) != number:
            target = base / f"shot_{renumber(number):04d}{rest}"
        else:
            continue
        moves.append((folder, base / f".{folder.name}.moving", target))
    for folder, waiting, _target in moves:
        folder.rename(waiting)
    for _folder, waiting, target in moves:
        waiting.rename(target)
