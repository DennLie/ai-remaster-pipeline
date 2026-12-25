#!/usr/bin/env python3
"""Give coloured stills the same colours wherever they show the same place or person.

An image model colours every still on its own, so a tree is green in one still and orange in the next.
First ``agree_stills`` gives like things one colour, also when the camera stands elsewhere; that takes a model.
Then a new still is compared with the stills that exist already: where both show the very same place, the new
one takes over those colours, and whatever else had the same colour in the new still changes with it.
Brightness never changes.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import find_ffmpeg, frame_range_input, resolve_path  # noqa: E402
from reference_sets import reference_items  # noqa: E402
from still_content import shadow_limit  # noqa: E402

from ai_remaster_gui.manifests import read_manifest_details  # noqa: E402

WIDTH = 576
FOLLOW_FRAMES = 120  # a person is followed through at most this many frames
NEAR_STILLS = 40  # stills of other shots that are compared, the nearest ones first
MIN_SHARED = 0.04  # share of the picture that two stills must have in common
MIN_POINTS = 25
SAME_COLOUR = 12.0  # distance of a and b up to which two stills agree


@dataclass(eq=False)
class Still:
    path: Path
    shot: int = 0
    frame: int = 0
    number: int = 0  # 0 is the first still of the shot

    change: np.ndarray | float = 0.0  # of a and b, at the small size

    @property
    def picture(self) -> np.ndarray:
        """The whole still in CIE Lab. It is read each time, since a film has far more stills than fit into memory."""
        image = cv2.imread(str(self.path))
        if image is None:
            raise FileNotFoundError(f"The coloured still cannot be read: {self.path}")
        return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

    @cached_property
    def lab(self) -> np.ndarray:
        picture = self.picture
        height, width = picture.shape[:2]
        return cv2.resize(picture, (WIDTH, max(16, round(height * WIDTH / width))), interpolation=cv2.INTER_AREA)

    @cached_property
    def grey(self) -> np.ndarray:
        return np.clip(self.lab[..., 0] * 2.55, 0, 255).astype(np.uint8)

    @cached_property
    def points(self) -> tuple:
        return cv2.SIFT_create(2000).detectAndCompute(self.grey, None)

    def recolour(self, change: np.ndarray) -> None:
        """Add a change of a and b, given at the small size."""
        self.lab[..., 1:] += change
        self.change = self.change + change

    def save(self, path: Path) -> None:
        picture = self.picture
        height, width = picture.shape[:2]
        chroma = picture[..., 1:] + cv2.resize(self.change, (width, height), interpolation=cv2.INTER_CUBIC)
        picture[..., 1:] = chroma * shadow_limit(picture[..., 0], chroma)[..., None]
        rgb = np.clip(cv2.cvtColor(picture, cv2.COLOR_LAB2BGR), 0, 1)
        part = path.with_name(f"{path.stem}.part.png")
        if not cv2.imwrite(str(part), np.round(rgb * 255).astype(np.uint8)):
            raise OSError(f"The matched still could not be written: {path}")
        part.replace(path)
        if path == self.path:
            self.change = 0.0

    def forget(self) -> None:
        """Free the memory; all of it can be read again."""
        for key in ("lab", "grey", "points"):
            self.__dict__.pop(key, None)


def _grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return x, y


def _flow(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(first, second, None)


def _at(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _alike(new: np.ndarray, old: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How sure it is, 0 to 1, that each place of ``new`` is the place x, y of ``old``."""
    def smooth(value: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(value, (0, 0), 4)

    here, there = new.astype(np.float32), _at(old, x, y).astype(np.float32)
    mean_here, mean_there = smooth(here), smooth(there)
    spread_here = np.maximum(smooth(here * here) - mean_here**2, 0) + 20
    spread_there = np.maximum(smooth(there * there) - mean_there**2, 0) + 20
    structure = (smooth(here * there) - mean_here * mean_there + 20) / np.sqrt(spread_here * spread_there)
    height, width = old.shape
    inside = ((x >= 2) & (y >= 2) & (x < width - 2) & (y < height - 2)).astype(np.uint8)
    return (
        cv2.erode(inside, np.ones((9, 9))) * np.clip((structure - 0.5) / 0.3, 0, 1)
        * np.exp(-(((mean_here - mean_there) / 14) ** 2))
    )


def _planes(new: Still, old: Still) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The same scenery found directly, however far apart both stills are: a few flat views, refined by flow."""
    (points, described), (old_points, old_described) = new.points, old.points
    if described is None or old_described is None or len(points) < MIN_POINTS or len(old_points) < MIN_POINTS:
        return []
    pairs = [
        pair[0] for pair in cv2.BFMatcher().knnMatch(described, old_described, k=2)
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    here = np.float32([points[pair.queryIdx].pt for pair in pairs])
    there = np.float32([old_points[pair.trainIdx].pt for pair in pairs])
    x, y = _grid(new.grey.shape)
    found = []
    for needed in (MIN_POINTS, 12, 12):
        if len(here) < needed:
            break
        view, fits = cv2.findHomography(here, there, cv2.USAC_MAGSAC, 3.0)
        if view is None or int(fits.sum()) < needed:
            break
        place = cv2.perspectiveTransform(np.stack([x, y], -1).reshape(-1, 1, 2), view).reshape(*x.shape, 2)
        rest = _flow(new.grey, _at(old.grey, place[..., 0], place[..., 1]))
        there_x, there_y = (_at(place[..., axis], x + rest[..., 0], y + rest[..., 1]) for axis in (0, 1))
        far = np.maximum(np.hypot(rest[..., 0], rest[..., 1]) - 6, 0) / 4
        found.append((there_x, there_y, _alike(new.grey, old.grey, there_x, there_y) * np.exp(-(far**2))))
        here, there = here[fits.ravel() == 0], there[fits.ravel() == 0]
    return found


def _followed(new: Still, old: Still, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What moves is followed through the grey ``frames`` from the new still to the old one."""
    grid_x, grid_y = _grid(new.grey.shape)
    x, y = grid_x, grid_y
    sure = np.ones(new.grey.shape, dtype=np.float32)
    for first, second in zip(frames, frames[1:]):
        forward, backward = _flow(first, second), _flow(second, first)
        step_x, step_y = _at(forward[..., 0], x, y), _at(forward[..., 1], x, y)
        x, y = x + step_x, y + step_y
        apart = np.hypot(step_x + _at(backward[..., 0], x, y), step_y + _at(backward[..., 1], x, y))
        sure *= np.exp(-((np.maximum(apart - 1, 0) / 1.5) ** 2))
    return x, y, sure * _alike(new.grey, old.grey, x, y)


def _change(new: Still, wanted: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """Change of a and b for the whole still, learnt where the wanted colours are known."""
    height, width = sure.shape
    small = (width // 4, height // 4)

    def reduced(value: np.ndarray) -> np.ndarray:
        return cv2.resize(value, small, interpolation=cv2.INTER_AREA)

    lab, trust = reduced(new.lab).reshape(-1, 3), reduced(sure).ravel()
    apart = reduced(wanted - new.lab[..., 1:]).reshape(-1, 2)
    x, y = _grid((small[1], small[0]))
    known = np.flatnonzero(trust > 0.5)
    if len(known) > 2500:
        known = np.random.default_rng(0).choice(known, 2500, replace=False)

    def closeness(place_weight: float) -> np.ndarray:
        values = np.column_stack([x.ravel() * place_weight, y.ravel() * place_weight, lab[:, 0] / 12, lab[:, 1:] / 10]).astype(np.float32)
        samples = values[known]
        distance = (values**2).sum(1)[:, None] + (samples**2).sum(1)[None] - 2 * values @ samples.T
        return np.exp(-np.maximum(distance, 0) / 2) * trust[known]

    # Things nearby count most, but the same colour further away changes with them.
    weight = closeness(4 / 60) + 0.05 * closeness(4 / 500)
    learnt = (weight @ apart[known]) / (weight.sum(1, keepdims=True) + 0.0075)
    learnt = cv2.resize(learnt.reshape(small[1], small[0], 2).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    sure = sure[..., None]
    return sure * (wanted - new.lab[..., 1:]) + (1 - sure) * learnt


def match(new: Still, others: Iterable[Still], frames_between=None) -> float:
    """Give ``new`` the colours of ``others``. Answers the share of the picture that they have in common."""
    best = np.zeros(new.grey.shape, dtype=np.float32)
    wanted = np.zeros((*new.grey.shape, 2), dtype=np.float32)
    others = list(others)
    # Following is slow, and the next still on either side already has the colours of those behind it.
    beside = [old for old in others if old.shot == new.shot and 0 < abs(old.frame - new.frame) <= FOLLOW_FRAMES]
    sides = ([old for old in beside if old.frame < new.frame], [old for old in beside if old.frame > new.frame])
    followed = {min(side, key=lambda old: abs(old.frame - new.frame)) for side in sides if side} if frames_between else set()
    for old in others:
        if old.grey.shape != new.grey.shape:
            continue
        found = _planes(new, old)
        if old in followed:
            frames = frames_between(new, old)
            if len(frames) > 1:
                found.append(_followed(new, old, frames))
        if not found or max(float((sure > 0.5).mean()) for _x, _y, sure in found) < MIN_SHARED:
            continue
        for x, y, sure in found:
            better = sure > best + 0.05  # an earlier still keeps its say where both are equally sure
            wanted[better], best[better] = _at(old.lab[..., 1:], x, y)[better], sure[better]
    shared = float((best > 0.5).mean())
    if shared < MIN_SHARED:
        return 0.0
    new.recolour(_change(new, wanted, best))
    return shared


def stills_of(rows: list[dict[str, str]]) -> list[Still]:
    """Every coloured still of the shot list that exists, each file once."""
    stills: dict[Path, Still] = {}
    for shot, row in enumerate(rows):
        for number, item in enumerate(reference_items(row)):
            path = resolve_path(item["color_reference"]) if item.get("color_reference") else None
            if path is not None and path.is_file():
                frame = str(item.get("selected_frame") or row.get("start_frame") or "0")
                stills.setdefault(path.resolve(), Still(path.resolve(), shot, int(float(frame)), number))
    return list(stills.values())


def film_frames(source: Path):
    """A function that reads the grey pictures from one still to another one out of the film."""
    ffmpeg = find_ffmpeg(None)

    def between(new: Still, old: Still) -> list[np.ndarray]:
        first, last = sorted((new.frame, old.frame))
        height, width = new.grey.shape
        given, trim = frame_range_input(ffmpeg, source, first, last + 1)
        command = [
            ffmpeg, "-v", "error", *given, "-an", "-vf", f"{trim},setpts=PTS-STARTPTS,scale={width}:{height}:flags=area,format=gray",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-",
        ]
        data = subprocess.run(command, check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        if len(data) != (last - first + 1) * height * width:
            return []
        frames = list(np.frombuffer(data, dtype=np.uint8).reshape(-1, height, width))
        return frames if new.frame == first else frames[::-1]

    return between


def _agreement(first: Still, second: Still) -> float | None:
    """How far two stills agree on the colours of what both show, 0 to 1. None: they show nothing in common."""
    if first.grey.shape != second.grey.shape:
        return None
    best = np.zeros(first.grey.shape, dtype=np.float32)
    alike = np.zeros(first.grey.shape, dtype=np.float32)
    for x, y, sure in _planes(first, second):
        apart = np.linalg.norm(_at(second.lab[..., 1:], x, y) - first.lab[..., 1:], axis=2)
        better = sure > best
        best[better], alike[better] = sure[better], np.exp(-((apart[better] / SAME_COLOUR) ** 2))
    known = best > 0.5
    return float(alike[known].sum() / known.size) if known.mean() >= MIN_SHARED else None


def leaders_first(stills: list[Still]) -> tuple[list[Still], set[frozenset[Still]]]:
    """The stills in the order in which they are to be matched, and the pairs that have nothing in common.

    A model colours one still of a place well and the next one badly. The still whose colours most of the others
    confirm goes first, so that they follow it, and not the one that happens to come first in the film.
    """
    support: dict[Still, float] = dict.fromkeys(stills, 0.0)
    strangers: set[frozenset[Still]] = set()
    in_film_order = sorted(stills, key=lambda still: still.frame)
    for place, still in enumerate(in_film_order):
        for other in in_film_order[place + 1:place + 1 + NEAR_STILLS // 2]:
            agreement = _agreement(still, other)
            if agreement is None:
                strangers.add(frozenset((still, other)))
            else:
                support[still] += agreement
                support[other] += agreement
        still.forget()
    return sorted(stills, key=lambda still: -support[still]), strangers


def match_new_stills(manifest: Path, new_paths: Iterable[Path], agree: Callable[[list[Still], list[Still]], int] | None = None) -> int:
    """Match the stills that were just made to the ones that existed before, and to each other.

    ``agree`` gets both and gives like things one colour before the stills are compared place by place."""
    source, _fields, rows = read_manifest_details(manifest)
    stills = stills_of(rows)
    waiting = {Path(path).resolve() for path in new_paths}
    settled = [still for still in stills if still.path not in waiting]
    film = resolve_path(source) if source else None
    between = film_frames(film) if film is not None and film.is_file() else None
    new = [still for still in stills if still.path in waiting]
    changed = agree(new, settled) if agree else 0
    order, strangers = leaders_first(new)
    for still in order:
        nearest = sorted(settled, key=lambda other: (other.shot != still.shot, abs(other.frame - still.frame)))
        for other in nearest[NEAR_STILLS:]:
            other.forget()
        # What lies far apart in one shot can still be followed through the pictures between.
        related = [other for other in nearest[:NEAR_STILLS] if other.shot == still.shot or frozenset((still, other)) not in strangers]
        shared = match(still, related, between)
        if shared:
            still.save(still.path)
            changed += 1
            print(f"Shot {still.shot + 1}: {shared:.0%} of the still is known from other stills; its colours follow them.", flush=True)
        settled.append(still)
    return changed


def follow_still(manifest: Path, leader: Path) -> int:
    """Carry the colours of one still, for example a corrected one, into every still that shows the same.
    Each of them counts as edited afterwards: Revert in its editor brings the still back as it was."""
    from ai_remaster_gui.paths import rel
    from ai_remaster_gui.references import next_reference_edit_output, set_reference_colour

    source, _fields, rows = read_manifest_details(manifest)
    stills = stills_of(rows)
    chosen = next((still for still in stills if still.path == leader.resolve()), None)
    if chosen is None:
        raise ValueError("This still is not part of the shot list.")
    film = resolve_path(source) if source else None
    between = film_frames(film) if film is not None and film.is_file() else None
    changed = 0
    for position, still in enumerate(stills, 1):
        print(f"Compared still {position}/{len(stills)}", flush=True)
        if still is chosen:
            continue
        if match(still, [chosen], between):
            edited = next_reference_edit_output(str(manifest), still.shot, still.number)
            still.save(edited)
            set_reference_colour(str(manifest), still.shot, still.number, rel(edited), rel(still.path))
            changed += 1
            print(f"The still of shot {still.shot + 1} follows.", flush=True)
        still.forget()
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Shot list (CSV).")
    parser.add_argument("--leader", type=Path, required=True, help="The coloured still whose colours the others take over.")
    args = parser.parse_args(argv)
    try:
        changed = follow_still(args.manifest, args.leader)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"{changed} other still(s) follow this one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
