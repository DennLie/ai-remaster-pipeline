"""Misst, ob in der Zaunszene von "Neighbors" (1920) dasselbe Ding in jeder Szene dieselbe Farbe hat.

    python benchmarks/zaunszene/messen.py bilder Neighbors.mkv ORDNER    holt die 115 Bilder aus dem Film
    python benchmarks/zaunszene/messen.py farben ORDNER                  misst das Ergebnis des Einfärbens

Dazwischen färbt das Programm selbst ein; der Befehl steht in der README daneben.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]

from common import find_ffmpeg  # noqa: E402

WIDTH, HEIGHT, RATE = 1920, 1080, 24


def stills() -> list[dict[str, int]]:
    with (HERE / "bilder.csv").open(encoding="utf-8") as handle:
        return [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def name(still: dict[str, int]) -> str:
    return f"szene_{still['szene']:02d}_{still['filmbild']}.png"


def fetch(film: Path, folder: Path) -> None:
    """The stills as grey pictures, and the shot list that the program wants for them."""
    wanted = {still["filmbild"]: still for still in stills()}
    first = min(wanted) // RATE * RATE
    grey = folder / "grau"
    grey.mkdir(parents=True, exist_ok=True)
    command = [find_ffmpeg(), "-v", "error", "-ss", str(first // RATE), "-i", str(film), "-an",
               "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,format=gray", "-frames:v", str(max(wanted) - first + 1), "-f", "rawvideo", "-"]
    found = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for number in range(first, max(wanted) + 1):
            data = process.stdout.read(WIDTH * HEIGHT)
            if len(data) < WIDTH * HEIGHT:
                break
            if number in wanted:
                cv2.imwrite(str(grey / name(wanted[number])), np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH))
                found += 1
    if found < len(wanted):
        raise SystemExit(f"Nur {found} von {len(wanted)} Bildern gefunden. Ist das der ganze Film mit {RATE} Bildern in der Sekunde?")
    with (folder / "szenen.csv").open("w", encoding="utf-8", newline="") as handle:
        table = csv.DictWriter(handle, ["start_frame", "end_frame", "selected_frame", "source_reference", "color_reference", "additional_references"])
        table.writeheader()
        for scene in sorted({still["szene"] for still in wanted.values()}):
            mine = sorted((still for still in wanted.values() if still["szene"] == scene), key=lambda still: -still["hauptbild"])
            numbers = [still["filmbild"] for still in mine]
            items = [{"selected_frame": str(still["filmbild"]), "source_reference": str(grey / name(still)), "color_reference": "", "prompt": ""} for still in mine]
            table.writerow({
                "start_frame": min(numbers), "end_frame": max(numbers) + 1, "selected_frame": numbers[0],
                "source_reference": items[0]["source_reference"], "color_reference": "", "additional_references": json.dumps(items[1:]),
            })
    print(f"{found} Bilder und die Szenenliste liegen in {folder}")


def measure(folder: Path) -> None:
    marks = json.loads((HERE / "stellen.json").read_text(encoding="utf-8"))
    pictures = {}
    for still in stills():
        if still["hauptbild"]:
            image = cv2.imread(str(folder / name(still)))
            if image is None:
                raise SystemExit(f"Es fehlt {folder / name(still)}")
            image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) if image.shape[:2] != (HEIGHT, WIDTH) else image
            small = cv2.resize(image[:, 240:1680], (400, 300), interpolation=cv2.INTER_AREA)
            pictures[still["szene"]] = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)

    def places(boxes: dict[str, list[int]]) -> list[np.ndarray]:
        return [pictures[int(scene)][top:bottom, left:right].reshape(-1, 3) for scene, (left, top, right, bottom) in boxes.items()]

    means = []
    print(f"{'':24s} Abstand im Mittel / größter")
    for thing, boxes in marks["gleiche Dinge"].items():
        # a and b as if everything were equally light: a colour in the shade has smaller ones
        colours = np.array([np.median(place[:, 1:] * (66 / (place[:, :1] + 16)), axis=0) for place in places(boxes)])
        means.append(float(np.linalg.norm(colours - np.median(colours, axis=0), axis=1).mean()))
        widest = max(float(np.linalg.norm(one - other)) for one in colours for other in colours)
        print(f"{thing:24s} {means[-1]:.1f} / {widest:.0f}")
    green = np.mean([((place[:, 1] < -1) & (place[:, 2] > 1)).mean() for place in places(marks["Pflanzen"])])
    print(f"{'alle zusammen':24s} {np.mean(means):.2f}\nGrün in den Pflanzen: {green:.2f} (darf nicht auf 0 sinken, sonst wird alles braun)")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["bilder", film, folder]:
            fetch(Path(film), Path(folder).resolve())
        case ["farben", folder]:
            measure(Path(folder))
        case _:
            raise SystemExit(__doc__)
