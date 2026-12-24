#!/usr/bin/env python3
"""Repair dust, blotches and running scratches in a whole film, in one go.

The film is read twice: once small, to follow scratches through every scene, and once to find and fill the damage.
Only what is damaged changes; the filling comes from the neighbouring pictures, in the 10 bits of the film. A few
pictures are held at a time and nothing but the repaired film is written. The Dust & Scratches page keeps masks and
exact copies of every picture instead, which is right for a scene that is looked at closely and far too much for a film.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import film_motion_repair as damage
import motion_clean
from artifact_ids import film_name, source_word
from common import ROOT, file_fingerprint, find_ffmpeg, resolve_path, resumable_output, root_relative, signature_path, write_signature
from intermediate_video import canonical_profile
from motion_clean import Picture
from stream_copy import require_frames

VERSION = 9
REPAIRS = ("motion_fill", "telea")
LABEL = "Dust & Scratches"
WHITE = 235.0
MISFIT = 20.0            # further off than this around a damaged place, a neighbour shows something else
SURVEY_SHARE = 20       # percent of the work that the first pass takes, for the progress


@dataclass
class Found:
    """The damage of one picture, and where its places lie in the neighbours that can fill it."""
    mask: np.ndarray
    halo: np.ndarray | None                      # a little larger; nothing is taken from there
    pair: tuple[int, int] | None
    fields: tuple[np.ndarray, ...]
    dust: bool
    scratch: bool
    lines: np.ndarray | None = None              # scratches that run through many pictures


@dataclass
class Count:
    dust: int = 0
    scratches: int = 0
    shares: list[float] = field(default_factory=list)       # of every picture, how much of it was repaired

    def places(self, wanted: int = 40) -> list[int]:
        """Pictures to look at, the worst first: from equal parts of the film, the one of each with the most damage."""
        part = max(1, -(-len(self.shares) // wanted))
        best = (max(range(at, min(at + part, len(self.shares))), key=self.shares.__getitem__) for at in range(0, len(self.shares), part))
        return sorted((frame for frame in best if self.shares[frame] > 0), key=lambda frame: -self.shares[frame])


def gray_of(picture: Picture) -> np.ndarray:
    """The brightness from black to white as 0 to 255, which is what the detection was made for."""
    return np.clip((picture.luma - motion_clean.BLACK) * (255 / (WHITE - motion_clean.BLACK)) + 0.5, 0, 255).astype(np.uint8)


def find(near: dict[int, damage.Frame], lines: list, aligner: damage.Aligner, sensitivity: float, grow: int) -> Found:
    here = near[0].gray
    h, w = here.shape
    pair = damage.neighbours(near) if min(h, w) >= 16 else None
    measured = aligner.measure(near, pair) if pair else None
    dust, _ = damage.find_dust(near, aligner, sensitivity, measured) if pair else (np.zeros((h, w), np.uint8), "")
    scratch, _ = damage.scratch_masks(here, lines)
    mask = dust | scratch
    kinds = bool(dust.any()), bool(scratch.any())
    if not any(kinds):
        return Found(mask, None, None, (), *kinds)
    if grow:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=grow)
    around = cv2.dilate(mask, np.ones((damage.margin(2, h / 480),) * 2, np.uint8))
    return Found(mask, around, pair, measured[:2] if measured else (), *kinds, scratch if kinds[1] else None)


def places(mask: np.ndarray, pad: int) -> list[tuple[slice, slice]]:
    """Rectangles that hold all of the damage with room around it: small ones, or the whole picture where that is less work."""
    h, w = mask.shape
    step = max(8, pad // 4)
    coarse = cv2.resize(mask, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)
    reach = 2 * -(-pad // step) + 1
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate((coarse > 0).astype(np.uint8), np.ones((reach, reach), np.uint8)))
    boxes, area = [], 0
    for left, top, width, height, _ in stats[1:count]:
        rows = slice(max(0, int(top * h / coarse.shape[0]) - 2), min(h, int((top + height) * h / coarse.shape[0]) + 2))
        cols = slice(max(0, int(left * w / coarse.shape[1]) - 2), min(w, int((left + width) * w / coarse.shape[1]) + 2))
        boxes.append((rows, cols))
        area += (rows.stop - rows.start) * (cols.stop - cols.start)
    return boxes if area < 0.7 * h * w else [(slice(0, h), slice(0, w))]


def _halved(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    even = cv2.copyMakeBorder(mask.astype(np.uint8), 0, 2 * h - mask.shape[0], 0, 2 * w - mask.shape[1], cv2.BORDER_REPLICATE)
    return even.reshape(h, 2, w, 2).max(axis=(1, 3)) > 0


def _fetch(plane: np.ndarray, x: np.ndarray, y: np.ndarray, how: int) -> np.ndarray:
    return cv2.remap(plane, x, y, how, borderMode=cv2.BORDER_REPLICATE)


def _filling(plane: np.ndarray, there: np.ndarray, where: tuple[slice, slice], x: np.ndarray, y: np.ndarray, seen: np.ndarray,
             size: int) -> tuple[np.ndarray, np.ndarray]:
    """This part of the picture as the neighbour shows it, as bright as its surroundings here, and how much of those both show.

    The brightness is matched so that flicker leaves no visible patch.
    """
    fill = _fetch(there, x, y, cv2.INTER_CUBIC)
    weight = cv2.blur(seen, (size, size))
    return fill + cv2.blur((plane[where] - fill) * seen, (size, size)) / np.maximum(weight, 1e-3), weight


def _inside_bars(luma: np.ndarray) -> tuple[int, int, int, int]:
    """First and last column and row of the picture between black bars. The picture trembles, the bars do not."""
    edges = []
    for axis in (0, 1):
        lit = np.flatnonzero(luma.max(axis=axis) > motion_clean.BLACK + 3)
        edges.append((int(lit[0]), int(lit[-1])) if lit.size else (0, luma.shape[1 - axis] - 1))
    (left, right), (top, bottom) = edges
    return left, top, right, bottom


def mend(near: dict[int, damage.Frame], repair: str, radius: int) -> Picture:
    """The picture with its damage filled from the neighbours, and from the surroundings where those have nothing."""
    picture, found = near[0].image, near[0].found
    if found.halo is None:
        return picture
    luma, chroma = picture.luma.copy(), [plane.copy() for plane in picture.chroma]
    h, w = luma.shape
    size = 2 * round(h / 16) + 1
    close = (damage.margin(8, h / 480),) * 2
    neighbours = [near[key] for key in found.pair] if found.pair and repair == "motion_fill" else []
    fields = [damage.Aligner.full(values, (h, w)) for values in found.fields] if neighbours else []
    from_left, from_top, to_right, to_bottom = _inside_bars(picture.luma)
    bars = [_inside_bars(frame.image.luma) for frame in neighbours]
    for rows, cols in places(found.mask, size // 2 + 2):
        # Colour has half the size; an even start keeps both planes on the same places. Black bars have no part in it.
        rows = slice(max(rows.start & ~1, (from_top + 1) & ~1), min(rows.stop, to_bottom + 1))
        cols = slice(max(cols.start & ~1, (from_left + 1) & ~1), min(cols.stop, to_right + 1))
        where = rows, cols
        mask = found.mask[where] > 0
        if not mask.any():
            continue
        chosen: list[np.ndarray] = []
        maps, seen = [], []
        if neighbours:
            y, x = np.mgrid[rows, cols].astype(np.float32)
            fills, usable = [], []
            for frame, to, (first, highest, last, lowest) in zip(neighbours, fields, bars):
                maps.append((np.clip(x + to[where][..., 0], first, last), np.clip(y + to[where][..., 1], highest, lowest)))
                hurt = _fetch(frame.found.halo, *maps[-1], cv2.INTER_LINEAR) > 0 if frame.found.halo is not None else np.zeros(mask.shape, bool)
                seen.append((~mask & ~hurt).astype(np.float32))
                fill, weight = _filling(picture.luma, frame.image.luma, where, *maps[-1], seen[-1], size)
                fills.append(fill)
                # Where something moved too fast to be followed, the neighbour shows something else around the place as well.
                misfit = cv2.blur(np.abs(picture.luma[where] - fill) * seen[-1], close) / np.maximum(cv2.blur(seen[-1], close), 1e-3)
                usable.append(~hurt & (weight > 0.02) & (misfit < MISFIT))
            differ = cv2.GaussianBlur(np.abs(fills[0] - fills[1]), (0, 0), 1.5)
            agree = differ < max(9.0, 4 * float(np.median(differ[~mask]))) if not mask.all() else np.ones(mask.shape, bool)
            chosen = [mask & usable[0] & (agree | ~usable[1])]
            chosen.append(mask & ~chosen[0] & usable[1] & (agree | ~usable[0]))
            for fill, spot in zip(fills, chosen):
                luma[where][spot] = np.clip(fill[spot], 0, 255)
        left = mask & ~np.logical_or.reduce(chosen) if chosen else mask
        line = mask & (found.lines[where] > 0) if found.lines is not None else np.zeros(mask.shape, bool)
        _from_around(luma, where, left, radius)
        if neighbours:
            # Marked in all three pictures and the same in all of them: a letter that trembles in the gate, say, and no damage that comes and goes.
            stays = _seen_in_both(left & ~line, picture.luma[where], luma[where], fills)
            luma[where][stays] = picture.luma[where][stays]
            mask &= ~stays
        if line.any():
            _without_line(luma, picture.luma, where, line, mask & ~line, fills if neighbours else [])
        for index, plane in enumerate(chroma):
            low = slice(rows.start // 2, (rows.stop + 1) // 2), slice(cols.start // 2, (cols.stop + 1) // 2)
            shape = plane[low].shape
            left = _halved(mask, shape)
            for frame, (x, y), clear, spot in zip(neighbours, maps, seen, chosen):
                spot = _halved(spot, shape) & left
                if not spot.any():
                    continue
                left &= ~spot
                if not frame.image.chroma:
                    plane[low][spot] = 128.0
                    continue
                x2, y2 = (_quarter(values, shape) for values in (x, y))
                fill, _ = _filling(picture.chroma[index], frame.image.chroma[index], low, x2, y2, _quarter(clear, shape, False), size // 2 | 1)
                plane[low][spot] = np.clip(fill[spot], 0, 255)
            _from_around(plane, low, left, max(1, radius // 2))
    return Picture(luma, chroma)


def _seen_in_both(spot: np.ndarray, was: np.ndarray, now: np.ndarray, neighbours: list[np.ndarray]) -> np.ndarray:
    """The places that both neighbours show as they were, and not at all as they have become."""
    count, labels = cv2.connectedComponents(spot.astype(np.uint8), connectivity=8)
    if count == 1:
        return spot
    changed, *apart = (np.bincount(labels.ravel(), np.abs(was - other).ravel(), count) for other in (now, *neighbours))
    stays = np.maximum(*apart) < 0.3 * changed
    stays[0] = False
    return stays[labels]


def _quarter(values: np.ndarray, shape: tuple[int, int], place: bool = True) -> np.ndarray:
    """At half the size; ``place`` says that the values are places, which are halved as well."""
    small = values[::2, ::2][:shape[0], :shape[1]]
    return small / 2 if place else small


def _from_around(plane: np.ndarray, where: tuple[slice, slice], spot: np.ndarray, radius: int) -> None:
    if spot.any():
        part = plane[where]
        part[spot] = cv2.inpaint(part.copy(), spot.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)[spot]


def _without_line(plane: np.ndarray, was: np.ndarray, where: tuple[slice, slice], line: np.ndarray, dust: np.ndarray,
                  neighbours: Iterable[np.ndarray] = ()) -> None:
    """Give back what a scratch takes along its way: grain, faces and letters under a thin scratch are still there.

    A dark scratch lets a share of the light through, a bright one a share of the darkness. That share hardly changes along the scratch,
    so it is measured over many rows, and what the picture shows in one of them does not matter. Where little is left under the scratch,
    or dust lies on it, the filling stays.
    """
    unit = was.shape[0] / 480
    part, flank, more = was[where], max(2, round(2 * unit)), max(1, round(unit))      # the line may be drawn a little beside the scratch
    dust = cv2.morphologyEx(dust.astype(np.uint8), cv2.MORPH_OPEN, np.ones((damage.margin(3, unit),) * 2, np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
    for label in range(1, count):
        left, top, width, height, _ = stats[label]
        own = labels[top:top + height, left:left + width] == label
        rows = np.flatnonzero(own.any(axis=1))
        first, last = own[rows].argmax(axis=1), width - 1 - own[rows, ::-1].argmax(axis=1)
        wide = int(np.median(last - first)) + 1 + 2 * more
        rows, cols = (top + rows)[:, None], left + first[:, None] - more + np.arange(-flank, wide + flank)
        if cols.min() < 0 or cols.max() >= part.shape[1]:
            continue
        strip, clean = part[rows, cols], ~dust[rows, cols].any(axis=1, keepdims=True)
        cols = cols[:, flank:-flank]
        beside = np.hstack((strip[:, :flank], strip[:, -flank:]))
        sides = beside[:, :flank].mean(axis=1), beside[:, flank:].mean(axis=1)
        base = np.linspace(*sides, wide + 2, axis=1)[:, 1:-1]
        strip = strip[:, flank:-flank]
        dark = np.median(strip - base, axis=0) < 0          # a bright scratch often runs close beside a dark one
        light, usual = (np.maximum(np.where(dark, value - 8, WHITE + 8 - value), 1) for value in (strip, base))
        # Along the edge of a letter or a post nobody knows how bright it would be. There it is the scratch it is above and below.
        level = np.abs(sides[0] - sides[1])[:, None] < 20
        weight = level & clean
        if weight.any():
            # The stem of a letter under the scratch is no part of it either. It takes far more than the scratch does in most rows.
            most = (1 - light / usual).max(axis=1, keepdims=True)
            weight &= most * usual.max(axis=1, keepdims=True) < np.median(most[weight]) * usual.max(axis=1, keepdims=True) + 60
        weight = weight.astype(np.float32)

        def along(values: np.ndarray, sigma: float) -> np.ndarray:
            return cv2.GaussianBlur((weight * values).astype(np.float32), (1, 0), 0.1, sigmaY=sigma * unit, borderType=cv2.BORDER_REPLICATE)
        # Where only a few rows tell, it is what the whole line shows. Where the whole line has only a few, in foam or along the edge of
        # a door post, nothing is known.
        told = min(float(weight.sum()) / unit / 35, float(level.mean()) / 0.4)
        rest = 0.1 * np.average(usual ** 2, axis=0, weights=weight[:, 0] + 1e-6) + 1
        whole = ((weight * usual * light).sum(axis=0) + 1) / ((weight * usual * usual).sum(axis=0) + 1)
        through = np.clip((along(usual * light, 30) + rest * whole) / (along(usual * usual, 30) + rest), 0, 1)
        # It is not quite straight and not everywhere as deep. But foam, a fold or a post that it crosses must not count as a part of it.
        taken = cv2.dilate(1 - through, np.ones((1, 3), np.uint8))
        most = 1.3 * np.minimum(taken, 1.3 * np.quantile(taken, 0.75, axis=0)) + 0.03
        share = np.clip((along(usual * light, 6) + rest * through) / (along(usual * usual, 6) + rest), np.maximum(1 - most, 0.05), 1)
        back = light / share
        back = np.where(dark, back + 8, WHITE + 8 - back)
        room = 0.3 * most * usual
        back += np.clip(along(base - back, 3) / np.maximum(along(np.ones_like(base), 3), 0.1), -room, room)
        # Nothing under it is much brighter or darker than what is around it, or what the neighbours show there.
        near, others = np.ones((damage.margin(9, unit), 1), np.uint8), [fill[rows, cols] for fill in neighbours]
        shown = np.stack((strip, *others))
        highest = np.maximum(cv2.dilate(beside.max(axis=1, keepdims=True), near), shown.max(axis=0))
        lowest = np.minimum(cv2.erode(beside.min(axis=1, keepdims=True), near), shown.min(axis=0))
        back = np.clip(back, lowest - 5, highest + 5)
        # What stands out even now is a part of the picture, a letter perhaps, if a neighbour shows it too. Otherwise it is dirt.
        known = np.minimum.reduce([np.abs(back - base), *(np.abs(back - other) for other in others)]) < 45
        trust = np.clip((share - 0.25) / 0.25, 0, 1) * (clean & (known | ~level))
        fill = plane[where][rows, cols]
        better = trust * back + (1 - trust) * fill
        if told < 1:
            # Then only what sets it apart from the filling on the whole goes, and no more of it than where it does tell.
            added = cv2.blur(strip - fill, (1, damage.margin(12, unit)))
            usual = 1.5 * np.median(added[level[:, 0]], axis=0) if level.any() else np.zeros(wide)
            careful = np.where(clean, strip - np.clip(added, np.minimum(usual, 0), np.maximum(usual, 0)), fill)
            better = careful + max(2 * told - 1, 0) * (better - careful)
        plane[where][rows, cols] = np.clip(better, 0, 255)


def repaired(pictures: Iterable[Picture], lines: damage.Lines, *, sensitivity: float, repair: str, grow: int, radius: int, count: Count, pixels: int = 0) -> Iterator[Picture]:
    aligner = damage.Aligner()

    def with_damage() -> Iterator[damage.Frame]:
        frames: list[damage.Frame] = []

        def jobs() -> Iterator[tuple]:
            for index, near in damage.windows(damage.load(pictures, gray_of=gray_of)):
                frames.append(near[0])
                yield near, lines.get(index, []), aligner, sensitivity, grow
        for found in damage.side_by_side(find, jobs(), pixels):
            frame = frames.pop(0)
            frame.found = found
            count.dust += found.dust
            count.scratches += found.scratch
            count.shares.append(float(np.count_nonzero(found.mask)) / found.mask.size)
            yield frame
    yield from damage.side_by_side(mend, ((near, repair, radius) for _, near in damage.windows(with_damage())), pixels)


def clean_video(ffmpeg: str, source: Path, target: Path, *, sensitivity: float = 0.65, repair: str = "motion_fill", grow: int = 0,
                radius: int = 3, profile: str = "high", label: str = LABEL) -> Count:
    film = motion_clean.Film(ffmpeg, source)
    count = Count()
    low = min(damage.WORK_HEIGHT, film.height)
    small = film.pictures(max(16, round(film.width * low / film.height)), low)
    lines = damage.survey_scratches(gray_of(picture) for picture in film.told(small, label, 0, SURVEY_SHARE))
    pictures = film.told(film.pictures(), label, SURVEY_SHARE, 100)
    result = repaired(pictures, lines, sensitivity=sensitivity, repair=repair, grow=grow, radius=radius, count=count, pixels=film.width * film.height)
    require_frames(ffmpeg, target, film.write(target, profile, result), "The repaired film")
    return count


def output_for(source: Path, values: dict[str, Any], profile: str) -> Path:
    identity = [VERSION, str(source.resolve()), parameters(values), canonical_profile(profile)]
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    return ROOT / "intermediate" / "dust_repaired" / f"{source_word(film_name(source))}_dust_{token}.mkv"


def report_path(output: Path) -> Path:
    return output.with_name(output.stem + ".report.json")


def signature(source: Path, values: dict[str, Any], profile: str) -> dict[str, Any]:
    return {
        "tool": "dust_video.py", "version": VERSION, "source": root_relative(source), "source_fingerprint": file_fingerprint(source),
        "parameters": values, "intermediate_profile": canonical_profile(profile),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True, help="a .mkv file")
    parser.add_argument("--sensitivity", type=float, default=0.65, help="0 finds only what is certain, 1 finds the most")
    parser.add_argument("--repair", choices=REPAIRS, default="motion_fill")
    parser.add_argument("--dilate", type=int, default=0, help="pixels that the repair reaches beyond the damage")
    parser.add_argument("--radius", type=int, default=3, help="how far around a place telea looks")
    parser.add_argument("--intermediate-profile", choices=("low", "medium", "high", "lossless"), default="high")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--force", action="store_true")
    return parser


def parameters(values: dict[str, Any]) -> dict[str, Any]:
    """The settings that shape the result, from the options of the page or of the command line."""
    return {
        "sensitivity": float(values.get("sensitivity", 0.65)), "repair": str(values.get("repair", "motion_fill")),
        "dilate": int(values.get("dilate", 0)), "radius": int(values.get("radius", 3)),
    }


def main() -> None:
    args = build_parser().parse_args()
    source, target = resolve_path(args.source).resolve(), resolve_path(args.output).resolve()
    if source == target or target.suffix.lower() != ".mkv":
        raise SystemExit("The repaired film needs a .mkv file of its own.")
    values = parameters(vars(args))
    signed = signature(source, values, args.intermediate_profile)
    if not args.force and report_path(target).is_file() and resumable_output(target, signed, video_like=source):
        write_signature(target, signed)
        print(json.dumps({"output": str(target), "reused": True}))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.stem}.partial.mkv")
    try:
        count = clean_video(find_ffmpeg(args.ffmpeg), source, partial, sensitivity=values["sensitivity"], repair=values["repair"],
                            grow=values["dilate"], radius=values["radius"], profile=args.intermediate_profile)
        signature_path(target).unlink(missing_ok=True)
        report_path(target).write_text(json.dumps({"frames": len(count.shares), "dust": count.dust, "scratches": count.scratches, "places": count.places()}), encoding="utf-8")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    write_signature(target, signed)
    print(f"Repaired dust in {count.dust} pictures and scratches in {count.scratches} pictures", flush=True)
    print(json.dumps({"output": str(target), "reused": False}))


if __name__ == "__main__":
    main()
