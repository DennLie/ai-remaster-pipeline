"""Which batch size of SeedVR2 flickers least? Upscales one clip in several ways and measures each.

    python benchmarks/messwerkzeuge/gruppen.py clip.mp4 ordner --comfy-url http://127.0.0.1:8189 --comfy-dir /pfad/zu/ComfyUI

Runs one job after the other through scripts/upscale_job.py, so the same protection holds. What is already in the
folder is measured again but not made again. --nur-messen contacts no ComfyUI. The clip needs movement and repeated
pictures, as old films shown at 24 pictures a second have them.

Columns: sprung = how much the result changes where the original repeats a picture (mean and the largest 5 %, in
grey levels of 255; 0 is best). geist = the largest share of the picture before that shows through (about 0 is
right, 0.3 was a visible double exposure). speicher = the most graphics memory in use, with what was loaded before.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import comfy_guard  # noqa: E402
from common import find_ffmpeg  # noqa: E402

VARIANTS = ["5/0", "5/2", "13/0", "13/3", "21/0", "21/4"]
WIDTH, HEIGHT = 480, 360


def pictures(film: Path) -> np.ndarray:
    raw = subprocess.run(
        [find_ffmpeg(), "-v", "error", "-i", str(film), "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH).astype(np.float32)


def measure(original: np.ndarray, result: np.ndarray) -> dict[str, float]:
    if len(original) != len(result):
        raise SystemExit(f"{len(result)} statt {len(original)} Bilder")
    moved = np.abs(np.diff(original, axis=0)).mean((1, 2))
    changed = np.abs(np.diff(result, axis=0)).mean((1, 2))[moved < 0.6]
    ghosts = {}
    for index in range(1, len(original)):
        step = original[index - 1] - original[index]
        clear = np.abs(step) > 25
        if clear.sum() > WIDTH * HEIGHT // 100:
            ghosts[index] = float((step[clear] * (result[index] - original[index])[clear]).sum() / (step[clear] ** 2).sum())
    worst = max(ghosts, key=ghosts.get, default=0)
    return {
        "wiederholt": len(changed),
        "sprung": round(float(changed.mean()), 2) if len(changed) else float("nan"),
        "sprung_max": round(float(np.quantile(changed, 0.95)), 2) if len(changed) else float("nan"),
        "geist": round(ghosts.get(worst, float("nan")), 2),
        "geist_bild": worst,
    }


def job(*arguments: str) -> dict:
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "upscale_job.py"), *arguments], capture_output=True, text=True)
    answer = json.loads(run.stdout.strip().splitlines()[-1])
    if not answer["ok"]:
        raise SystemExit(f"{answer['error']}: {answer['message']}")
    return answer


def upscale(clip: Path, target: Path, variant: str, args: argparse.Namespace) -> dict[str, float]:
    size, overlap = variant.split("/")
    begun = time.monotonic()
    number = str(job(
        "start", "--input", str(clip), "--output", str(target), "--height", str(args.height), "--comfy-url", args.comfy_url,
        "--comfy-dir", args.comfy_dir, "--batch-size", size, "--batch-overlap", overlap,
    )["job"])
    used = 0.0
    try:
        while (state := job("status", number))["state"] not in {"done", "failed", "cancelled"}:
            try:
                device = comfy_guard.request(args.comfy_url, "/system_stats")["devices"][0]
                used = max(used, (device["vram_total"] - device["vram_free"]) / 2**30)
            except (OSError, ValueError, LookupError):
                pass
            time.sleep(2)
    except KeyboardInterrupt:
        job("cancel", number)
        raise
    if state["state"] != "done":
        return {"fehler": state["message"][:200]}
    return {"sekunden": round(time.monotonic() - begun), "speicher_gb": round(used, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path)
    parser.add_argument("ordner", type=Path)
    parser.add_argument("--comfy-url", default="")
    parser.add_argument("--comfy-dir", default="")
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--varianten", nargs="+", default=VARIANTS, metavar="GROESSE/UEBERLAPPUNG")
    parser.add_argument("--nur-messen", action="store_true")
    args = parser.parse_args()
    clip, folder = args.clip.resolve(), args.ordner.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not args.nur_messen:
        args.comfy_url = comfy_guard.checked_url(args.comfy_url)
        comfy_guard.install([args.comfy_url])
    original = pictures(clip)
    table = folder / "messung.json"
    rows = json.loads(table.read_text(encoding="utf-8")) if table.exists() else {}
    for variant in args.varianten:
        target = folder / f"gruppe_{variant.replace('/', '_')}.mp4"
        row = rows.setdefault(variant, {})
        if not target.exists():
            if args.nur_messen:
                continue
            row.clear()
            row.update(upscale(clip, target, variant, args))
        if target.exists():
            row.update(measure(original, pictures(target)))
        table.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(variant, json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
