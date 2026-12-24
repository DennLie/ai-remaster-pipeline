#!/usr/bin/env python3
"""Train scripts/dust_judge.onnx, the small network with which film_motion_repair.py tells damage from movement.

It learns from a clean film that is made to look old: grain, weave, flicker, fades, a flat sky, rain, posts that pass by, the
marks of compression, and damage whose place is known. Nothing of a real old film goes in, so there is no doubt about rights:
the shipped file was trained on Tears of Steel, (CC) Blender Foundation, mango.blender.org, under CC BY 3.0.

    train_dust_judge.py make  --film clean.mp4 --folder practice --count 3600
    train_dust_judge.py learn --folder practice --minutes 55 --weights first.pt
    train_dust_judge.py make  --film clean.mp4 --folder practice --count 2000 --first 10000 --mistakes-of first.onnx
    train_dust_judge.py learn --folder practice --minutes 60 --weights second.pt --start first.pt

"learn" writes the .onnx beside the .pt. The second round practises on what the first one gets wrong, and
the shipped file had three more of the same kind, the last two with torn scratches and rubbed cards as well. All of it runs on a
processor; it needs torch and onnx, which the use of the result does not. docs/dust-judge.md has the measurements.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import film_motion_repair as damage
from common import find_ffmpeg

WIDTH, HEIGHT, PATCH, PICTURES = 768, 432, 96, 7
SECOND_ROUND = 10000        # practice pieces from this number on were made with --mistakes-of
# Pictures of Tears of Steel that the measurements in docs/dust-judge.md use; nothing near them is trained on.
KEPT_FOR_TESTS = (600, 1360, 1547, 2036, 2458, 2877, 3001, 3499, 3905, 4231, 5402, 5728, 6286, 6753, 7927, 8552)


# ---- an old film -----------------------------------------------------------------------------------------------------

def grain(rng: np.random.Generator, shape: tuple[int, ...], size: float) -> np.ndarray:
    values = rng.normal(0, 1, shape).astype(np.float32)
    if size > 0.3:
        values = cv2.GaussianBlur(values, (0, 0), size)
    return values / (values.std() + 1e-6)


def between(rng: np.random.Generator, low: float, high: float) -> float:
    """As often from 1 to 2 as from 10 to 20."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def read(ffmpeg: str, film: str, first: int, step: int, zoom: float, at: tuple[float, float]) -> np.ndarray:
    look = (f"crop=ih*16/9:ih,select=not(mod(n\\,{step})),crop=iw/{zoom}:ih/{zoom}:(iw-ow)*{at[0]}:(ih-oh)*{at[1]},"
            f"scale={WIDTH}:{HEIGHT}:flags=bicubic,format=gray")
    data = subprocess.run([ffmpeg, "-v", "error", "-ss", str(first / 24), "-i", film, "-vf", look, "-frames:v", str(PICTURES),
                           "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float32)


def compressed(ffmpeg: str, film: np.ndarray, quality: int) -> np.ndarray:
    raw = ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}", "-r", "20", "-i", "-"]
    small = subprocess.run([ffmpeg, "-v", "error", *raw, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", str(quality),
                            "-f", "matroska", "-"], input=film.tobytes(), capture_output=True, check=True).stdout
    data = subprocess.run([ffmpeg, "-v", "error", "-f", "matroska", "-i", "-", "-vf", "format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"],
                          input=small, capture_output=True, check=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, HEIGHT, WIDTH)


def flying(rng: np.random.Generator, film: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rain, snow, thrown things and posts passing by: in the next picture they are elsewhere, not gone.

    Also where something is that flies too far for the network to see it again. For such things find_dust searches the
    neighbours by itself; if they counted as clean, the network would learn to doubt every single dark spot.
    """
    n, h, w = film.shape
    kind = rng.choice(["rain", "snow", "post", "ball"], p=[0.35, 0.3, 0.2, 0.15])
    light = float(rng.choice([1, -1], p=[0.7, 0.3])) * rng.uniform(25, 110) * rng.uniform(0.4, 1)
    count = int(rng.integers(*{"rain": (15, 260), "snow": (10, 260), "post": (1, 5), "ball": (1, 7)}[kind]))
    start = rng.uniform(0, 1, (count, 2)) * (h, w)
    if kind == "rain":
        speed = np.array([rng.uniform(12, 60), rng.uniform(-14, 14)]) * (1 + rng.normal(0, 0.04, (count, 1)))
        tail, thick = speed * rng.uniform(0.3, 0.9), np.full(count, int(rng.integers(1, 3)))
    elif kind == "snow":
        speed = np.array([rng.uniform(1, 18), rng.uniform(-14, 14)]) * (1 + rng.normal(0, 0.12, (count, 1)))
        tail, thick = speed * rng.uniform(0, 0.3), rng.integers(1, 5, count)
    elif kind == "post":
        speed = np.stack([np.zeros(count), np.full(count, rng.uniform(4, 34) * rng.choice([1, -1]))], 1)
        tail, thick = np.stack([np.full(count, h * 2.0), rng.uniform(-20, 20, count)], 1), rng.integers(1, 12, count)
        start[:, 0] = -h / 2
    else:
        speed = rng.normal(0, 14, (count, 2))
        tail, thick = speed * rng.uniform(0, 0.4), rng.integers(5, 28, count)
    result, too_far = [], np.zeros(film.shape, bool)
    fast = np.linalg.norm(speed, axis=1) > 20
    for t in range(n):
        drawn, places = np.zeros((2, h, w), np.uint8), start + speed * t
        if kind in ("rain", "snow"):
            places = (places + rng.normal(0, 0.25, places.shape)) % (h, w)
        for (y, x), (ty, tx), width, far in zip(places, tail, thick, fast):
            cv2.line(drawn[int(far)], (int(x * 16), int(y * 16)), (int((x + tx) * 16), int((y + ty) * 16)), 255, int(width), cv2.LINE_AA, 4)
        result.append(film[t] + light * cv2.GaussianBlur(drawn.max(axis=0), (0, 0), 0.5) / 255.0)
        too_far[t] = cv2.dilate(drawn[1], np.ones((9, 9), np.uint8)) > 0       # with room for the weave
    return np.stack(result), too_far


def blob(rng: np.random.Generator, size: float, length: float, rough: float) -> np.ndarray:
    reach, turn = int(size * max(1, length) * 1.7) + 4, rng.uniform(0, np.pi)
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(np.float32)
    along, across = -x * np.sin(turn) + y * np.cos(turn), x * np.cos(turn) + y * np.sin(turn)
    edge = np.hypot(across, along / length) / size + rough * grain(rng, x.shape, max(1, size / 2.5))
    return np.clip((1 - edge) * size / rng.uniform(0.8, 2.5) + 0.5, 0, 1)


def add_at(plane: np.ndarray, y: int, x: int, what: np.ndarray) -> None:
    reach = what.shape[0] // 2
    top, left = max(0, y - reach), max(0, x - reach)
    bottom, right = min(plane.shape[0], y + reach + 1), min(plane.shape[1], x + reach + 1)
    if bottom > top and right > left:
        plane[top:bottom, left:right] += what[top - y + reach:bottom - y + reach, left - x + reach:right - x + reach]


def hair(rng: np.random.Generator, length: float, width: float) -> np.ndarray:
    turn, bend, points = rng.uniform(0, 2 * np.pi), rng.normal(0, 0.12), [np.array([rng.uniform(0, WIDTH), rng.uniform(0, HEIGHT)])]
    for _ in range(max(2, int(length / 3))):
        turn += bend + rng.normal(0, 0.15)
        points.append(points[-1] + 3 * np.array([np.cos(turn), np.sin(turn)]))
    drawn = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.polylines(drawn, [np.round(np.array(points) * 16).astype(np.int32)], False, 255, max(1, round(width * 2)), cv2.LINE_AA, 4)
    return cv2.GaussianBlur(drawn.astype(np.float32) / 255, (0, 0), max(0.45, 0.4 * width))


def wear(rng: np.random.Generator, count: float, bright: float, power: float, streaky: float) -> tuple[np.ndarray, np.ndarray]:
    """What the damage adds to one picture (specks, blotches, hairs, short scratches, rubbed places), and where its scratches are."""
    added, scratched = np.zeros((HEIGHT, WIDTH), np.float32), np.zeros((HEIGHT, WIDTH), bool)
    for _ in range(rng.poisson(count)):
        kind = 0.9 if rng.random() < streaky else rng.random()
        sign = 1 if rng.random() < bright else -1
        much, y, x = sign * between(rng, 7, power), int(rng.integers(0, HEIGHT)), int(rng.integers(0, WIDTH))
        if kind < 0.62:
            add_at(added, y, x, much * blob(rng, between(rng, 0.6, 3.2), float(rng.choice([1, 1, 1.6, 2.5])), 0.18))
        elif kind < 0.72:
            spot = blob(rng, between(rng, 3, 16), rng.uniform(1, 2.2), rng.uniform(0.2, 0.5))
            add_at(added, y, x, much * spot * np.clip(1 + rng.uniform(0, 0.5) * grain(rng, spot.shape, 2), 0, 1.5))
        elif kind < 0.80:
            added += much * hair(rng, rng.uniform(8, 70), rng.uniform(0.5, 1.4))
        elif kind < 0.97:
            length, width, lean = int(between(rng, 10, 170)), rng.uniform(0.45, 1.3), rng.normal(0, 0.01)
            rows = np.arange(max(0, y - length // 2), min(HEIGHT, y + length // 2))
            if len(rows):
                middle = x + lean * (rows - y)[:, None]
                line = np.exp(-0.5 * ((np.arange(WIDTH, dtype=np.float32)[None] - middle) / width) ** 2)
                line *= np.clip(np.minimum(rows - rows[0] + 1, rows[-1] - rows + 1) / 3, 0, 1)[:, None]
                added[rows] += sign * between(rng, 4, max(12, power / 2)) * line * (1 + 0.3 * grain(rng, (len(rows), 1), 3))
                scratched[rows] |= line > 0.35
        else:
            for _ in range(int(rng.integers(5, 30))):
                add_at(added, y + int(rng.normal(0, 14)), x + int(rng.normal(0, 14)), much * rng.uniform(0.4, 1) * blob(rng, rng.uniform(0.6, 1.6), 1, 0.2))
    return added, scratched


def streaks(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rubbed film: upright streaks side by side that jump sideways from picture to picture, torn to pieces, black and white in turn.

    Also where a picture has one in the same place as the picture before or after it: there no neighbour shows what is below.
    """
    added = np.zeros((n, HEIGHT, WIDTH), np.float32)
    rows, cols = np.arange(HEIGHT, dtype=np.float32)[:, None], np.arange(WIDTH, dtype=np.float32)[None]
    middle, spread = (rng.choice([0, WIDTH]) if rng.random() < 0.4 else rng.uniform(0, WIDTH)), between(rng, 10, 250)
    jump, run = between(rng, 2, 30), rng.normal(0, 25)
    for _ in range(int(rng.integers(1, 7))):
        x, y, length = middle + rng.normal(0, spread), rng.uniform(0, HEIGHT), between(rng, 30, 900)
        width, power, lean = between(rng, 0.5, 3.5), between(rng, 12, 170), rng.normal(0, 0.015)
        torn, sign, mixed = rng.uniform(1.5, 25), rng.choice([-1, 1]), rng.random() < 0.5
        for t in range(n):
            x, y = x + rng.normal(0, jump), y + run + rng.normal(0, 15)
            if rng.random() < 0.15:
                continue
            tone = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, 1)).astype(np.float32), (0, 0), sigmaX=0.1, sigmaY=torn)
            tone = tone / (tone.std() + 1e-6) + (0 if mixed else 1.2)
            tone = np.clip(tone, -1.6 if mixed else 0, 1.6) * np.clip((length / 2 - np.abs(rows - y)) / 6 + 0.5, 0, 1)
            path = x + lean * (rows - y) + 0.6 * np.cumsum(rng.normal(0, 0.3, (HEIGHT, 1)), 0)
            added[t] += sign * power * tone * np.exp(-0.5 * ((cols - path) / width) ** 2)
    there = np.stack([cv2.dilate((np.abs(one) > 3).astype(np.uint8), np.ones((3, 5), np.uint8)) > 0 for one in added])
    covered = np.zeros_like(there)
    covered[1:] |= there[1:] & there[:-1]
    covered[:-1] |= there[:-1] & there[1:]
    return added, covered


def card(rng: np.random.Generator, n: int) -> np.ndarray:
    """A title between the scenes: letters and lines on black. Where there is nothing but black, the motion search finds anything."""
    drawn = np.zeros((HEIGHT, WIDTH), np.uint8)
    for _ in range(int(rng.integers(0, 4))):
        inset = int(rng.integers(8, 90))
        cv2.rectangle(drawn, (inset, inset), (WIDTH - inset, HEIGHT - inset), int(rng.integers(120, 256)), int(rng.integers(1, 6)), cv2.LINE_AA)
    for line in range(int(rng.integers(1, 7))):
        text = "".join(rng.choice(list("ABCDEFGHIKLMNOPRSTUVWabcdefghiklmnoprstuvw  .,"), int(rng.integers(4, 30))))
        cv2.putText(drawn, text, (int(rng.integers(60, 240)), 90 + 52 * line), int(rng.choice([0, 3, 4, 5, 6])), rng.uniform(0.7, 1.6), 255,
                    int(rng.integers(1, 4)), cv2.LINE_AA)
    ground, light = rng.uniform(4, 45), rng.uniform(170, 250)
    return np.repeat((ground + (light - ground) * cv2.GaussianBlur(drawn.astype(np.float32) / 255, (0, 0), rng.uniform(0.4, 1.2)))[None], n, 0)


def old_film(rng: np.random.Generator, ffmpeg: str, source: str, last: int, harder: bool) -> tuple[np.ndarray, ...]:
    """Some pictures of a worn film, how much the damage changed, its short scratches, and what is not to be learned from."""
    step = int(rng.choice([1, 2, 3], p=[0.3, 0.45, 0.25] if harder else [0.45, 0.4, 0.15]))     # silent films move further from picture to picture
    first = 0
    while not first or any(abs(first - kept) <= 130 for kept in KEPT_FOR_TESTS):
        first = int(rng.integers(min(300, last // 2), last))
    film = read(ffmpeg, source, first, step, round(rng.uniform(1, 1.8), 3), (round(rng.random(), 3), round(rng.random(), 3)))
    n = len(film)
    # The lens and the copy.
    if rng.random() < 0.6:
        blur = rng.uniform(0.4, 1.6)
        film = np.stack([cv2.GaussianBlur(picture, (0, 0), blur) for picture in film])
    if rng.random() < 0.5:
        sharpen = rng.uniform(0.5, 1.2)
        film = np.stack([picture + sharpen * (picture - cv2.GaussianBlur(picture, (0, 0), 1.5)) for picture in film])
    film = 255 * np.clip(film / 255, 0, 1) ** rng.uniform(0.55, 1.5)
    dark, light = rng.uniform(0, 45), rng.uniform(190, 255)
    film = dark + film * (light - dark) / 255
    # What happens in the scene.
    skip = np.zeros(film.shape, bool)
    if harder and (titled := rng.random() < 0.08):
        film = card(rng, n)
    if harder and not titled and rng.random() < 0.4:
        film, skip = flying(rng, film)
    if harder and rng.random() < 0.15:
        film = film * np.linspace(1, rng.uniform(0, 0.8), n)[::int(rng.choice([1, -1]))][:, None, None]
    if harder and not titled and rng.random() < 0.3:       # a flat sky or wall, on which the motion search finds nothing
        edge = np.cumsum(rng.normal(0, 1.2, WIDTH))
        edge = cv2.GaussianBlur((edge - edge.mean() + rng.uniform(0.25, 0.75) * HEIGHT).astype(np.float32)[None], (0, 0), rng.uniform(2, 20))[0]
        rows = np.arange(HEIGHT, dtype=np.float32)[:, None]
        sky = np.clip((edge[None] - rows) / rng.uniform(0.8, 3) + 0.5, 0, 1)
        film = film * (1 - sky) + sky * (rng.uniform(90, 240) + rng.uniform(-30, 30) * rows / HEIGHT)
    if rng.random() < 0.75:
        size = rng.uniform(0.2, 2.2)
        path = np.cumsum(rng.normal(0, size * 0.6, (n, 2)), 0) * 0.5 + rng.normal(0, size * 0.5, (n, 2))
        film = np.stack([cv2.warpAffine(picture, np.float32([[1, 0, x], [0, 1, y]]), (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                         for picture, (x, y) in zip(film, path)])
    if rng.random() < 0.12:     # a title that stands over the moving picture
        title = np.zeros((HEIGHT, WIDTH), np.uint8)
        for _ in range(int(rng.integers(1, 4))):
            text = "".join(rng.choice(list("ABCDEFGHIKLMNOPRSTUVWabcdefghiklmnoprstuvw  .,"), int(rng.integers(6, 26))))
            cv2.putText(title, text, (int(rng.integers(10, 300)), int(rng.integers(60, HEIGHT - 20))), int(rng.choice([0, 3, 4, 5, 6])),
                        rng.uniform(0.6, 1.8), 255, int(rng.integers(1, 4)), cv2.LINE_AA)
        film = film + (rng.uniform(190, 250) - film) * (title / 255.0)
    # The light and the grain.
    if rng.random() < 0.7:
        film = film * (1 + rng.uniform(0.01, 0.09) * rng.normal(0, 1, n))[:, None, None]
    if rng.random() < 0.3:
        film = film * (1 + rng.uniform(0.02, 0.08) * np.stack([
            cv2.resize(rng.normal(0, 1, (3, 4)).astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC) for _ in range(n)]))
    much, size = between(rng, 0.7, 9), rng.uniform(0.45, 1.4)
    film = np.stack([picture + grain(rng, picture.shape, size) * much * (0.4 + 0.6 * np.sin(np.pi * np.clip((picture - 16) / 219, 0, 1))) for picture in film])
    # The damage.
    count = 0.0 if rng.random() < (0.35 if harder else 0.12) else between(rng, 1, 180)
    bright, streaky, power = float(rng.choice([0.05, 0.5, 0.95])), 0.0, rng.uniform(40, 200)
    if harder and rng.random() < 0.3:
        streaky, count = rng.uniform(0.3, 0.9), count * int(rng.integers(1, 3))
    parts = [wear(rng, count, bright, power, streaky) for _ in range(n)]
    added, scratched = np.stack([part[0] for part in parts]), np.stack([part[1] for part in parts])
    if harder and rng.random() < 0.35:
        torn, covered = streaks(rng, n)
        added, skip = added + torn, skip | covered
    for _ in range(rng.poisson(1.5) if rng.random() < 0.5 else 0):      # scratches that run on are followed elsewhere
        x, width, strength = rng.uniform(5, WIDTH - 5), rng.uniform(0.5, 2), rng.choice([-1, 1]) * rng.uniform(5, 80)
        top, bottom = (0, HEIGHT) if rng.random() < 0.5 else sorted(rng.integers(0, HEIGHT, 2))
        for t in range(n):
            x += rng.normal(0, 0.5)
            away = np.abs(np.arange(WIDTH, dtype=np.float32) - x)
            film[t][top:bottom] += strength * np.exp(-0.5 * (away / width) ** 2)
            skip[t][top:bottom, away < 4 * width + 2] = True
    changed = np.abs(np.clip(film + added, 0, 255) - np.clip(film, 0, 255))
    worn = np.clip(np.round(film + added), 0, 255).astype(np.uint8)
    if rng.random() < 0.65:
        worn = compressed(ffmpeg, worn, int(rng.integers(12, 29)))
    if harder and rng.random() < 0.25:
        worn = compressed(ffmpeg, worn, int(rng.integers(18, 30)))
    return worn, changed, scratched, skip


# ---- practice pieces ---------------------------------------------------------------------------------------------------

def seen_by_the_judge(near: dict[int, damage.Frame], aligner: damage.Aligner) -> np.ndarray | None:
    x, pair = near[0].gray.astype(np.float32), damage.neighbours(near)
    if pair is None:
        return None
    to_a, to_b, error, _ = aligner.fields(near, pair)
    a, b = (aligner._warp(near[key].gray, to, cv2.INTER_CUBIC).astype(np.float32) for key, to in zip(pair, (to_a, to_b)))
    light = [damage._grid_median(x - image) for image in (a, b)]
    a, b = a + light[0], b + light[1]
    noise = np.maximum(1.4826 * damage._grid_median(np.abs(x - (a + b) / 2)), 1.0)
    return damage.Judge.planes(x, a, b, [near[key].gray.astype(np.float32) + lift for key, lift in zip(pair, light)], noise, error)


def pick(rng: np.random.Generator, score: np.ndarray | None) -> tuple[int, int]:
    """A corner for a patch: anywhere, or more likely where the patch holds much of ``score``."""
    if score is not None:
        inside = cv2.boxFilter(score.astype(np.float32), -1, (PATCH, PATCH), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:HEIGHT - PATCH, :WIDTH - PATCH]
        if inside.max() > 0:
            chance = np.maximum(inside.ravel().astype(np.float64), 0)
            return divmod(int(rng.choice(chance.size, p=chance / chance.sum())), WIDTH - PATCH)
    return int(rng.integers(0, HEIGHT - PATCH)), int(rng.integers(0, WIDTH - PATCH))


def make_one(job: tuple) -> int:
    seed, folder, ffmpeg, source, last, first_judge = job
    target = Path(folder) / f"{seed:05d}.npz"
    if target.exists():
        return 0
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    worn, changed, scratched, skip = old_film(rng, ffmpeg, source, last, bool(first_judge))
    judge = damage.Judge(Path(first_judge)) if first_judge else None
    aligner, seen, answers = damage.Aligner(), [], []
    wanted = set(rng.choice(len(worn), 2, replace=False).tolist()) if len(worn) > 3 else set()
    for t, near in damage.windows(damage.load(iter(worn))):
        planes = seen_by_the_judge(near, aligner) if t in wanted else None
        if planes is None:
            continue
        noise = planes[7] / 8
        hit = (changed[t] > np.maximum(4, 1.1 * noise)) | (scratched[t] & (changed[t] > np.maximum(2.5, 0.45 * noise)))
        # 0 clean, 1 damaged, 2 too faint to tell, a scratch that runs on, or something that flies far
        answer = np.where(hit, 1, np.where((changed[t] > 1.2) | skip[t], 2, 0)).astype(np.uint8)
        if judge:
            chance = judge.chance(planes)
            missed, wrong, shares = hit & (chance < 0.5), (chance > 0.3) & (answer == 0), (2, 6, 1)
        else:
            missed, wrong, shares = hit, (np.minimum(np.abs(planes[0]), np.abs(planes[1])) > 4 * noise) & ~hit, (3, 3, 3)
        for score, share in zip((missed, wrong, None), shares):
            for _ in range(share):
                y, x = pick(rng, score)
                seen.append(np.clip(np.round(planes[:, y:y + PATCH, x:x + PATCH]), -127, 127).astype(np.int8))
                answers.append(answer[y:y + PATCH, x:x + PATCH])
    if seen:
        np.savez(target, seen=np.stack(seen), answers=np.stack(answers))
    return len(seen)


def make(args: argparse.Namespace) -> None:
    Path(args.folder).mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    jobs = [(seed, args.folder, ffmpeg, args.film, args.last, args.mistakes_of) for seed in range(args.first, args.first + args.count)]
    with Pool(args.cores) as pool:
        for done, _ in enumerate(pool.imap_unordered(make_one, jobs), 1):
            if done % 100 == 0 or done == len(jobs):
                print(f"{done} of {len(jobs)}", flush=True)


# ---- the network -------------------------------------------------------------------------------------------------------

def network():
    import torch
    from torch import nn

    def layer(before: int, after: int, stride: int = 1, spread: int = 1) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(before, after, 3, stride, spread, spread), nn.ReLU())

    class Network(nn.Module):
        """Looks at three sizes of the picture; 93,313 numbers."""

        def __init__(self, a: int = 16, b: int = 28, c: int = 40) -> None:
            super().__init__()
            self.one = nn.Sequential(layer(9, a), layer(a, a))
            self.two = nn.Sequential(layer(a, b, 2), layer(b, b))
            self.three = nn.Sequential(layer(b, c, 2), layer(c, c), layer(c, c, 1, 2), layer(c, c))
            self.up2, self.mix2 = nn.ConvTranspose2d(c, b, 2, 2), layer(2 * b, b)
            self.up1, self.mix1 = nn.ConvTranspose2d(b, a, 2, 2), layer(2 * a, a)
            self.out = nn.Conv2d(a, 1, 1)

        def forward(self, x):
            one = self.one(x)
            two = self.two(one)
            two = self.mix2(torch.cat([self.up2(self.three(two)), two], 1))
            return self.out(self.mix1(torch.cat([self.up1(two), one], 1)))
    return Network()


def pieces(files: list[Path]):
    import torch
    sizes = [np.load(path)["answers"].shape[0] for path in files]
    seen, answers = np.empty((sum(sizes), 9, PATCH, PATCH), np.int8), np.empty((sum(sizes), PATCH, PATCH), np.uint8)
    at = 0
    for path, size in zip(files, sizes):
        with np.load(path) as piece:
            seen[at:at + size], answers[at:at + size] = piece["seen"], piece["answers"]
        at += size
    return torch.from_numpy(seen), torch.from_numpy(answers)


def shares_above(net, seen, answers) -> tuple[np.ndarray, np.ndarray]:
    """For the chances 0, 0.001 ... 1: which share of the clean and of the damaged points gets more than that."""
    import torch
    counts = np.zeros((2, 1001))
    with torch.no_grad():
        for at in range(0, len(seen), 64):
            chance = torch.sigmoid(net(seen[at:at + 64].float() / 32))[:, 0].numpy()
            for kind in (0, 1):
                counts[kind] += np.bincount((chance[answers[at:at + 64].numpy() == kind] * 1000).astype(int), minlength=1001)
    wrong, right = (values[::-1].cumsum()[::-1] / max(1, values.sum()) for values in counts)
    return wrong, right


def save(net, seen, answers, target: Path) -> None:
    """Write the .onnx. How sure a network is depends on its practice material, and the search goes by fixed limits. So the
    answers are shifted until a chance of 0.5 means what it always meant: 10 of 10,000 clean points get more."""
    import torch
    half = int(np.argmax(shares_above(net, seen, answers)[0] * 1e4 < 10)) / 1000
    with torch.no_grad():
        net.out.bias -= math.log(half / (1 - half))
    print(f"what was {half} is now 0.5")
    axes = {name: {2: "height", 3: "width"} for name in ("seen", "answer")}
    torch.onnx.export(net.eval(), torch.zeros(1, 9, HEIGHT, WIDTH), str(target), input_names=["seen"],
                      output_names=["answer"], dynamic_axes=axes, opset_version=13, dynamo=False)


def learn(args: argparse.Namespace) -> None:
    import torch
    from torch.nn import functional

    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    files = sorted(Path(args.folder).glob("*.npz"))
    checked, used = files[::40], [path for at, path in enumerate(files) if at % 40]
    (seen, answers), (check_seen, check_answers) = pieces(used), pieces(checked)
    old = sum(int(path.stem) < SECOND_ROUND for path in used)
    old = round(len(seen) * old / len(used))
    net = network()
    if args.start:
        net.load_state_dict(torch.load(args.start))
    net = net.to(memory_format=torch.channels_last)
    rate = 1.5e-3 if args.start else 2e-3
    optimizer = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-4)
    swap = torch.tensor([1, 0, 2, 4, 3, 6, 5, 7, 8])                                    # the two neighbours change places
    sign = torch.tensor([-1.0] * 7 + [1.0, 1.0]).view(1, 9, 1, 1)                       # a negative of the film

    def check() -> str:
        wrong, right = shares_above(net, check_seen, check_answers)
        limits = [(share, int(np.argmax(wrong * 1e4 < share))) for share in (1, 3, 10, 30)]
        return ", ".join(f"{100 * right[at]:.0f}% at {share} wrong of 10,000 (above {at / 1000})" for share, at in limits)

    begun, step, middle = time.time(), 0, 0.0
    while (share := (time.time() - begun) / (args.minutes * 60)) < 1:
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1, (step + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * share)) + 1e-5
        chosen = rng.integers(0, len(seen), 48)
        if 0 < old < len(seen):
            chosen = np.where(rng.random(48) < 0.6, rng.integers(old, len(seen), 48), rng.integers(0, old, 48))
        x, y = seen[chosen].float() / 32, answers[chosen]
        if rng.random() < 0.5:
            x, y = x.flip(3), y.flip(2)
        if rng.random() < 0.5:
            x, y = x.flip(2), y.flip(1)
        if rng.random() < 0.5:
            x = x[:, swap]
        if rng.random() < 0.5:
            x = x * sign
        answer, truth, known = net(x.to(memory_format=torch.channels_last))[:, 0], (y == 1).float(), y != 2
        # A clean place taken for damage weighs twice as much as damage overlooked, and what is already right hardly counts.
        weight = torch.where(truth > 0, 1.0, 2.0) * (0.1 + (torch.sigmoid(answer.detach()) - truth).abs()) * known
        loss = 10 * (functional.binary_cross_entropy_with_logits(answer, truth, reduction="none") * weight).sum() / known.sum()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step += 1
        middle = float(loss.detach()) if step == 1 else 0.99 * middle + 0.01 * float(loss.detach())
        if step % 1000 == 0:
            print(f"{step} steps, {(time.time() - begun) / 60:.0f} minutes, loss {middle:.4f}: found {check()}", flush=True)
            torch.save(net.state_dict(), args.weights)
    torch.save(net.state_dict(), args.weights)
    print(f"{step} steps: found {check()}")
    save(net, check_seen, check_answers, Path(args.weights).with_suffix(".onnx"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    making = commands.add_parser("make", help="make practice pieces")
    making.add_argument("--film", required=True, help="a clean film whose licence allows this")
    making.add_argument("--folder", required=True)
    making.add_argument("--count", type=int, default=3600)
    making.add_argument("--first", type=int, default=0, help="number of the first piece")
    making.add_argument("--last", type=int, default=15300, help="last picture of the film to use; the titles after it teach little")
    making.add_argument("--mistakes-of", default="", help="an .onnx of the first round: make harder pieces, mostly of what it gets wrong")
    making.add_argument("--cores", type=int, default=4)
    making.add_argument("--ffmpeg")
    making.set_defaults(run=make)
    learning = commands.add_parser("learn", help="train on the practice pieces")
    learning.add_argument("--folder", required=True)
    learning.add_argument("--minutes", type=float, default=55)
    learning.add_argument("--weights", required=True, help="the .pt file to write; the .onnx goes beside it")
    learning.add_argument("--start", default="", help="the .pt file to go on from")
    learning.set_defaults(run=learn)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
