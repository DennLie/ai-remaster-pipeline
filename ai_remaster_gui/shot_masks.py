"""Masks of one shot: cutting the shot out of the film, and adding objects to its archive.

A mask archive counts frames from the first rendered frame of its shot, which lies before the
cut when the previous shot fades in. Everything that makes masks goes through ``shot_span`` so
that masks and colouring agree on what frame 0 is.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType

from .config import ROOT, SCRIPTS
from .manifests import manifest_source_video
from .paths import resolve
from .rle_masks import MaskObjectMetadata, ShotMaskArchive


@dataclass(frozen=True)
class ShotSpan:
    """Frames of a shot as the colouriser renders them."""

    video: Path
    start: int
    count: int
    selected_frame: int | None

    def local_frame(self, film_frame: int | None) -> int:
        """Position of a film frame inside the shot, kept within it."""
        if film_frame is None:
            film_frame = self.start if self.selected_frame is None else self.selected_frame
        return max(0, min(self.count - 1, int(film_frame) - self.start))


def script(name: str) -> ModuleType:
    """A module of the scripts folder: what works on a film there and here is written once."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


def shot_spans(manifest: Path, video: Path | None = None) -> dict[int, ShotSpan]:
    """Frame range of every enabled shot, by its number in the shot list."""
    colorizer = script("colorize_video")
    listed_video, rows = colorizer.read_manifest(manifest)
    source = video or resolve(listed_video or manifest_source_video(manifest) or "")
    if not rows or not source.is_file():
        return {}
    info = colorizer.video_info(source)
    plan, _transitions = colorizer.film_plan(manifest, rows, int(info["frames"]), float(info["fps"]))
    return {
        number: ShotSpan(source, item["start"], item["end"] - item["start"], colorizer.optional_int(row.get("selected_frame")))
        for number, row, item in zip(colorizer.manifest_shot_numbers(manifest, rows), rows, plan)
    }


@contextmanager
def shot_clip(span: ShotSpan) -> Iterator[Path]:
    """A lossless file holding only this shot, so a tracker cannot run on into the rest of the film."""
    colorizer = script("colorize_video")
    cache = ROOT / ".cache" / "shot_clips"
    cache.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(suffix=".mkv", dir=cache)
    os.close(handle)
    clip = Path(name)
    try:
        ffmpeg = colorizer.find_ffmpeg(None)
        source_input, trim = colorizer.frame_range_input(ffmpeg, span.video, span.start, span.start + span.count)
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", *source_input,
                "-vf", f"{trim},setpts=PTS-STARTPTS",
                "-an", "-c:v", "ffv1", str(clip),
            ],
            check=True, capture_output=True, text=True,
        )
        yield clip
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not cut the shot out of {span.video.name}: {exc.stderr.strip()[-300:]}") from exc
    finally:
        clip.unlink(missing_ok=True)


def _same_object(first: MaskObjectMetadata, second: MaskObjectMetadata) -> bool:
    if first.entity_id and second.entity_id:
        return (first.entity_id, first.variant_id) == (second.entity_id, second.variant_id)
    return first.name.strip().casefold() == second.name.strip().casefold()


def add_to_archive(path: Path, new: ShotMaskArchive) -> ShotMaskArchive:
    """Save ``new`` at ``path``, keeping masks of other objects that are already there.

    An object that was masked before is replaced. Masks of a shot whose length has changed
    since belong to other frames and are dropped.
    """
    objects: list[tuple[ShotMaskArchive, MaskObjectMetadata]] = [(new, item) for item in new.objects]
    height, width = new.height, new.width
    if path.is_file():
        old = ShotMaskArchive.load_npz(path)
        if old.frame_count == new.frame_count and abs(old.width * new.height - new.width * old.height) <= 0.01 * new.width * old.height:
            kept = [item for item in old.objects if not any(_same_object(item, other) for other in new.objects)]
            objects = [(old, item) for item in kept] + objects
            height, width = max((old.height, old.width), (new.height, new.width))
    merged = ShotMaskArchive(new.shot_id, new.frame_count, height, width, [])
    for obj_id, (source, item) in enumerate(objects, start=1):
        merged.add_object(replace(item, obj_id=obj_id))
        for frame in range(new.frame_count):
            mask = source.get_mask_at_size(frame, item.obj_id, height, width)
            if mask is not None:
                merged.set_mask(frame, obj_id, mask)
    partial = path.with_name(f".{path.name}.partial.npz")
    merged.save_npz(partial)
    os.replace(partial, path)
    return merged
