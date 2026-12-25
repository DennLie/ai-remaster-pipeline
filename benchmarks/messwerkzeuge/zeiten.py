"""Misst, wie lange die Reparaturschritte auf diesem Rechner brauchen. Sie rechnen nur auf dem Prozessor.

    python benchmarks/messwerkzeuge/zeiten.py AUSSCHNITT.mkv [gleichzeitig]

Der Ausschnitt sollte kurz sein, etwa 5 Sekunden in Full HD. Mit "gleichzeitig" (zum Beispiel 2) laufen so viele
gleiche Schritte nebeneinander: Bleibt die Zeit fast gleich, lohnt es sich, mehrere Filme zugleich zu bearbeiten.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
STEPS = {
    "Bildstand": ("stabilize_video.py",),
    "Flackern": ("deflicker_video.py", "--method", "motion"),
    "Staub und Kratzer": ("dust_video.py",),
    "Rauschen": ("denoise_video.py", "--method", "motion"),
}


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    clip, together = Path(sys.argv[1]).resolve(), int(sys.argv[2]) if len(sys.argv) == 3 else 1
    film = cv2.VideoCapture(str(clip))
    pictures = 0
    while film.grab():
        pictures += 1
    if not pictures:
        raise SystemExit(f"{clip} lässt sich nicht lesen.")
    print(f"{pictures} Bilder, {os.cpu_count()} Kerne, {together} gleichzeitig", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        for step, (script, *options) in STEPS.items():
            began = time.perf_counter()
            runs = [
                subprocess.Popen(
                    [sys.executable, str(ROOT / "scripts" / script), "--source", str(clip), "--output", str(Path(folder, f"{script}{number}.mkv")), "--force", *options],
                    cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                )
                for number in range(together)
            ]
            errors = [run.communicate()[1] for run in runs]
            seconds = time.perf_counter() - began
            if any(run.returncode for run in runs):
                print(f"{step:18s} FEHLER\n{errors[0][-800:]}", flush=True)
            else:
                print(f"{step:18s} {seconds:6.1f} s, {seconds / pictures / together:.3f} s je Bild", flush=True)


if __name__ == "__main__":
    main()
