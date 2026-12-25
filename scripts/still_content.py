"""What a grey still shows, as far as its colours depend on it: black borders, text cards, and letters on their own."""

from __future__ import annotations

import cv2
import numpy as np

_WIDTH = 640
_EDGE = 0.07  # frames, damage and the rounded corners of the picture window lie in this outer part
_BLACK = 8
_DARK = 110


def shadow_limit(lightness: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """What to scale a and b of CIE Lab with, so that shadows are no more colourful than in a real colour film.

    Nine tenths of the dark places in 23 stills of one have less than about twice their lightness.
    """
    return np.minimum(1.0, 2.0 * lightness / np.maximum(np.linalg.norm(chroma, axis=-1), 1e-3))


def picture_area(grey: np.ndarray) -> tuple[slice, slice]:
    """Rows and columns of the picture inside black borders; both are empty if everything is black."""
    lit = grey > _BLACK
    columns, rows = np.flatnonzero(lit.mean(0) > 0.05), np.flatnonzero(lit.mean(1) > 0.05)
    if not len(columns) or not len(rows):
        return slice(0, 0), slice(0, 0)
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1)


def _letters(marks: np.ndarray) -> tuple[int, np.ndarray]:
    """How many marks are letters, and where: five or more of about one size, side by side on a common line."""
    _count, numbered, places, _middles = cv2.connectedComponentsWithStats(marks, connectivity=8)
    left, top, wide, high, area = places[1:].T
    foot, limit = top + high, marks.shape[0]
    fitting = np.flatnonzero(
        (high >= 5) & (high <= 0.13 * limit) & (wide <= 3.5 * high) & (area >= 8) & (wide + high < 0.3 * limit)
    )
    letter = np.zeros(len(high), dtype=bool)
    for tallest in fitting[np.argsort(-high[fitting], kind="stable")]:
        if letter[tallest]:
            continue
        size = high[tallest]
        line = fitting[
            ~letter[fitting] & (np.abs(foot[fitting] - foot[tallest]) <= 0.13 * size + 1)
            & (high[fitting] >= 0.45 * size) & (high[fitting] <= 1.1 * size)
        ]
        line = line[np.argsort(left[line], kind="stable")]
        gaps = left[line][1:] - (left + wide)[line][:-1]
        for words in np.split(line, np.flatnonzero(gaps > 2.2 * size) + 1):
            if len(words) >= 5:
                letter[words] = True
    return int(letter.sum()), np.isin(numbered, np.flatnonzero(letter) + 1)


def is_text_card(grey: np.ndarray) -> bool:
    """Whether this 8-bit grey picture is light writing on a dark ground, as between the scenes of a silent film.

    It is one if most of its thin bright marks are letters and it is dark around them. Measured on 729 stills of eight
    films, also enlarged into a wide picture, sharpened, cut and darkened: about 65 of 78 cards were found, among them
    cards in ornamental frames and on patterned grounds, and no scene was taken for one, not even with a shop sign.
    Not found: cards with one or two short words, and those torn into the scene before or after them.
    """
    inside = grey[picture_area(grey)]
    if not inside.size or np.median(inside) >= _DARK:
        return False
    # Black borders make the writing look small. On a card that is black itself, though, they reach up to the writing.
    return _mostly_letters(grey) or _mostly_letters(inside)


def is_lone_paper(grey: np.ndarray) -> bool:
    """Whether this 8-bit grey picture is a letter or a note on its own: an even light sheet, and black on every side.

    An image model has nothing to go by there and makes it turquoise or green. All 9 stills of such notes in one film
    were found, and none of about 3900 other pictures from eight films was taken for one.
    """
    inside = grey[picture_area(grey)]
    if not inside.size:
        return False
    size = (320, max(16, round(inside.shape[0] * 320 / inside.shape[1])))
    small = cv2.resize(inside, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    rough = cv2.GaussianBlur(np.abs(small - cv2.GaussianBlur(small, (0, 0), 4)), (0, 0), 3)
    black, paper = small < 32, (small > 200) & (rough < 4)
    edge = round(0.05 * small.shape[0])
    sides = (black[:edge], black[-edge:], black[:, :edge], black[:, -edge:])
    return paper.mean() > 0.15 and (black | paper).mean() > 0.55 and min(side.mean() for side in sides) > 0.7


def stays_grey(grey: np.ndarray) -> bool:
    """Whether this 8-bit grey picture is to have no colour at all."""
    return is_text_card(grey) or is_lone_paper(grey)


def _mostly_letters(grey: np.ndarray) -> bool:
    height, width = grey.shape
    grey = cv2.resize(grey, (_WIDTH, max(16, round(height * _WIDTH / width))), interpolation=cv2.INTER_AREA)
    bright = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    brightest = float(np.percentile(bright, 99.5))
    if brightest < 25:
        return False
    marks = (bright > 0.5 * brightest).astype(np.uint8)
    above, side = round(_EDGE * grey.shape[0]), round(_EDGE * _WIDTH)
    marks[:above] = marks[-above:] = marks[:, :side] = marks[:, -side:] = 0
    letters, letter_pixels = _letters(marks)
    if not letters:
        return False
    # Dots, commas and letters that run into each other lie close to the letters that were recognised.
    writing = cv2.dilate(letter_pixels.astype(np.uint8), np.ones((9, 25), np.uint8)) > 0
    share = float(marks[writing].sum() / marks.sum())
    ground = float(np.median(grey[~writing]))
    if ground >= _DARK or not (letters >= 6 and share > 0.57 or letters >= 30 and share > 0.45):
        return False
    # A shop sign in a scene is writing too. But there other things are as light as the letters; on a card it is dark
    # around them, except for an ornament, which counts only where there is much writing.
    around = np.zeros_like(writing)
    around[above:-above, side:-side] = True
    around &= cv2.dilate(writing.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    if not around.any():
        return False
    contrast = float(np.median(grey[letter_pixels])) - ground
    light = float(np.percentile(grey[around], 95)) - ground
    return light < (0.95 if letters >= 40 else 0.65) * contrast
