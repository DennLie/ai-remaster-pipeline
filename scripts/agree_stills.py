"""Give the same thing the same colour in every scene, also when the camera has moved.

An image model guesses the colours of each still anew, so one fence is yellow in one scene and red in the next.
Another model recognises that two places of two stills show the same kind of thing. Such places agree here on one
colour: the one that most scenes have. Brightness never changes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from still_content import picture_area

if TYPE_CHECKING:
    from match_stills import Still

GRID = 32  # places per side of a still
NEAR = 100  # stills that are compared, the nearest ones in the film first
BLOCK = 200  # new stills that agree at a time; the next ones follow those before them
ROUNDS = 10

# From trials with 31 scenes of a silent film and nine things in them marked by hand. Their colours were 4.6 apart in
# CIE Lab, and are 1.1 apart now. Plants went brown when unlike things had more say.
LIKENESS = 0.2  # how fast the say of a place shrinks with its unlikeness, which is 0 to 2
LIGHT = 25.0  # the same for its lightness
OWN_SAY = 0.15  # of the colour that the still itself had, where a scene that shows the very same has 1
OUTLIER = 6.0  # colours further apart than this count less and less, so that most decide and not the average
DOUBT = 7.0  # the less alike two places are, the less a colour this far away is taken over

Recogniser = Callable[[np.ndarray], torch.Tensor]


def recogniser(model: torch.nn.Module, device: torch.device) -> Recogniser:
    """A function that describes each place of a grey picture by numbers that are alike for like things."""
    def describe(grey: np.ndarray) -> torch.Tensor:
        side = GRID * model.patches.kernel_size[0]
        shrinks = grey.shape[0] * grey.shape[1] > side * side
        grey = cv2.resize(grey, (side, side), interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC)
        with torch.inference_mode():
            places = model(torch.from_numpy(grey.astype(np.float32) / 255).to(device)[None])[0]
        return F.normalize(places, dim=-1)

    return describe


def _places(values: np.ndarray) -> torch.Tensor:
    small = cv2.resize(values, (GRID, GRID), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(small.reshape(GRID * GRID, -1).astype(np.float32))


def _in_one_light(lab: np.ndarray) -> np.ndarray:
    """a and b as if everything were equally light: a colour in the shade has smaller ones."""
    return lab[..., 1:] * (66 / (lab[..., :1] + 16))


@dataclass(eq=False)
class _View:
    still: Still
    area: tuple[slice, slice]
    looks: torch.Tensor
    light: torch.Tensor
    colour: torch.Tensor  # in one light
    now: torch.Tensor


def _view(still: Still, describe: Recogniser, device: torch.device) -> _View | None:
    area = picture_area(still.grey)
    lab = still.lab[area]
    # Text cards, and stills that somebody wants black and white, have no colour to offer.
    if not lab.size or np.abs(lab[..., 1:]).mean() < 0.5:
        still.forget()
        return None
    colour = _places(_in_one_light(lab)).to(device)
    view = _View(still, area, describe(still.grey[area]), _places(lab[..., 0]).to(device)[:, 0], colour, colour)
    still.forget()
    return view


def _partners(view: _View, others: list[_View]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each place its most similar place in each other still: the number of it, its say and the unlikeness."""
    places = GRID * GRID
    unlike = (2 - 2 * view.looks @ torch.cat([other.looks for other in others]).T).clamp(min=0)
    unlike, best = unlike.view(places, len(others), places).min(2)
    best = best + torch.arange(len(others), device=best.device) * places
    light = torch.cat([other.light for other in others])[best]
    # Several stills of one scene have one say together.
    shots = torch.tensor([other.still.shot for other in others], device=best.device)
    together = (shots[:, None] == shots[None]).sum(0)
    return best, torch.exp(-unlike / LIKENESS - ((view.light[:, None] - light) / LIGHT) ** 2) / together, unlike


def _settle(views: list[_View], known: list[_View]) -> None:
    """The new ``views`` agree with each other and with those ``known`` before, which keep their colours."""
    everybody = sorted([*views, *known], key=lambda view: view.still.frame)
    found = []
    for view in views:
        others = sorted((other for other in everybody if other is not view), key=lambda other: abs(other.still.frame - view.still.frame))[:NEAR]
        found.append((view, others, _partners(view, others)) if others else None)
    for _ in range(ROUNDS):
        for view, others, (best, say, unlike) in filter(None, found):
            theirs = torch.cat([other.now for other in others])[best]
            # In one light the colours of dark things lie far apart, although hardly anybody sees it. There a model
            # only guesses: such a difference is no reason for doubt, and the still's own colour has less say.
            seen = ((view.light[:, None] + 16) / 66).clamp(max=1) ** 2
            apart = seen * ((theirs - view.now[:, None]) ** 2).sum(-1)
            say = say * torch.exp(-unlike * apart / (0.6 * DOUBT**2)) / (1 + apart / OUTLIER**2)
            own = OWN_SAY * seen / (1 + ((view.colour - view.now) ** 2).sum(-1, keepdim=True) / OUTLIER**2)
            view.now = (own * view.colour + (say[..., None] * theirs).sum(1)) / (own + say.sum(1, keepdim=True))


def _spread(lab: np.ndarray, change: np.ndarray) -> np.ndarray:
    """The change of each place for every pixel, along the edges of the picture."""
    height, width = lab.shape[:2]
    looks = np.dstack([lab[..., 0] / 10, _in_one_light(lab) / 6]).astype(np.float32)
    places = _places(looks).numpy().reshape(GRID, GRID, 3)
    change = change.reshape(GRID, GRID, 2)
    y, x = (np.arange(height) + 0.5) / height * GRID - 0.5, (np.arange(width) + 0.5) / width * GRID - 0.5
    row, column = np.round(y).astype(int), np.round(x).astype(int)
    total, weights = np.zeros((height, width, 2), np.float32), np.full((height, width), 1e-9, np.float32)
    for down in range(-2, 3):
        for right in range(-2, 3):
            rows, columns = np.clip(row + down, 0, GRID - 1), np.clip(column + right, 0, GRID - 1)
            near = np.exp(-((row + down - y) ** 2) / 2)[:, None] * np.exp(-((column + right - x) ** 2) / 2)[None]
            alike = np.exp(-((looks - places[rows][:, columns]) ** 2).sum(-1) / 2)
            weight = (near * (alike + (1e-6 if down == right == 0 else 0))).astype(np.float32)
            total += weight[..., None] * change[rows][:, columns]
            weights += weight
    return total / weights[..., None] * ((lab[..., :1] + 16) / 66)


def _around(new: list[Still], others: list[Still]) -> list[Still]:
    """Those of the ``others`` that a new still can be compared with."""
    frames = np.array([still.frame for still in others])
    wanted: set[int] = set()
    for still in new:
        wanted.update(np.argsort(np.abs(frames - still.frame), kind="stable")[:NEAR].tolist())
    return [others[index] for index in sorted(wanted)]


def agree(new: Iterable[Still], settled: Iterable[Still], describe: Recogniser, device: torch.device) -> int:
    """Give the ``new`` stills common colours, and save them. Answers how many have changed."""
    new, settled = sorted(new, key=lambda still: still.frame), list(settled)
    known: dict[Still, _View | None] = {}
    changed = 0
    for first in range(0, len(new), BLOCK):
        block = new[first:first + BLOCK]
        known = {still: known[still] if still in known else _view(still, describe, device) for still in _around(block, settled)}
        made = {still: _view(still, describe, device) for still in block}
        views = [view for view in made.values() if view]
        _settle(views, [view for view in known.values() if view])
        for view in views:
            still = view.still
            whole = np.zeros((*still.grey.shape, 2), dtype=np.float32)
            whole[view.area] = _spread(still.lab[view.area], (view.now - view.colour).cpu().numpy())
            if np.abs(whole).max() > 0.5:
                still.recolour(whole)
                still.save(still.path)
                changed += 1
            still.forget()
        known.update(made)
        settled += block
        print(f"Compared the colours of the same things in {first + len(block)}/{len(new)} stills.", flush=True)
    return changed
