#!/usr/bin/env python3
"""Compare every shot of a coloured film with its coloured stills and with the Color Bible.

The verdict of each shot goes into the shot list, with a sentence that says what is wrong and the frame
that shows it. The program ends with 0 when the check itself ran, whatever it found.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for folder in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import colorize_video  # noqa: E402

from ai_remaster_gui.color_bible_context import canonical_shot_id, find_shot_mask_archive_candidates  # noqa: E402
from ai_remaster_gui.color_bible_db import Film, QCEvent, ShotRecord  # noqa: E402
from ai_remaster_gui.color_bible_service import ColorBibleService  # noqa: E402
from ai_remaster_gui.color_bible_targets import resolve_shot_targets  # noqa: E402
from ai_remaster_gui.color_check import WIDTH, ShotCheck, check_shot, read_frames  # noqa: E402
from ai_remaster_gui.color_qc import extract_reference_lab  # noqa: E402
from ai_remaster_gui.manifests import read_manifest_details, write_manifest_details  # noqa: E402
from ai_remaster_gui.rle_masks import ShotMaskArchive  # noqa: E402

COLUMNS = ("qc_status", "qc_failure_codes", "qc_note", "qc_frame")
SAME_SHOT = ("start", "end", "start_frame", "end_frame")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Shot list (CSV).")
    parser.add_argument("--colorized-video", type=Path, required=True, help="The coloured film.")
    parser.add_argument("--masks-dir", type=Path, help="Folder with the masks of the Color Bible objects.")
    parser.add_argument("--film-id", default="", help="Film in the Color Bible.")
    parser.add_argument("--color-bible-db", type=Path, help="Color Bible database.")
    parser.add_argument("--output-json", type=Path, help="Write a report with all measured values.")
    parser.add_argument("--update-manifest", action="store_true", help="Write the verdicts into the shot list.")
    parser.add_argument("--record-db", action="store_true", help="Record the verdicts in the Color Bible database.")
    return parser


def objects_of_shot(
    service: ColorBibleService | None, film_id: str, shot: int, count: int, lead: int, masks_dir: Path | None,
) -> list[tuple[str, tuple[float, float], Any]]:
    """Name, wanted a and b, and mask of every Color Bible object with a colour in this shot."""
    if service is None or not film_id or masks_dir is None or not masks_dir.is_dir():
        return []
    path = find_shot_mask_archive_candidates(masks_dir, shot, film_id=film_id, shot_id=canonical_shot_id(film_id, shot))
    if path is None:
        return []
    try:
        archive = ShotMaskArchive.load_npz(path)
    except Exception as exc:  # a damaged file must not end the check of the other shots
        print(f"The masks of shot {shot + 1} could not be read: {exc}", file=sys.stderr)
        return []
    lead = lead if archive.frame_count > count else 0
    names = {item.obj_id: item.name for item in archive.objects}
    found = []
    for number, target in resolve_shot_targets(service, film_id, shot, archive.objects).by_object.items():
        _light, a, b = extract_reference_lab(target.stats)

        def mask_at(frame: int, height: int, width: int, number: int = number) -> np.ndarray | None:
            return archive.get_mask_at_size(frame + lead, number, height, width) if frame + lead < archive.frame_count else None

        found.append((names.get(number, "Object"), (a, b), mask_at))
    return found


def lead_in(before: dict[str, str] | None, fps: float) -> int:
    """Masks of a shot that the previous one fades into also cover this many frames before its cut."""
    return int(round(colorize_video.transition_seconds(before) * fps)) // 2 if before else 0


def check(shot: dict[str, Any], video: Path, info: dict[str, Any]) -> ShotCheck:
    stills = []
    # colorize_video.row_references falls back to the grey still, which would make a grey film right.
    for item in colorize_video.reference_items(shot["row"]):
        path = colorize_video.resolve_path(item["color_reference"]) if item.get("color_reference") else None
        picture = cv2.imread(str(path)) if path and path.is_file() else None
        if picture is not None:
            frame = colorize_video.optional_int(item.get("selected_frame"))
            stills.append((-1 if frame is None else frame - shot["start"], cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)))
    height = max(16, round(info["height"] * WIDTH / info["width"] / 2) * 2)
    ffmpeg = colorize_video.find_ffmpeg(None)
    source, trim = colorize_video.frame_range_input(ffmpeg, video, shot["start"], shot["end"])
    command = [
        ffmpeg, "-v", "error", *source, "-an", "-vf", f"{trim},setpts=N/FRAME_RATE/TB,scale={WIDTH}:{height}:flags=area",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return check_shot(read_frames(command, WIDTH, height), shot["end"] - shot["start"], stills, shot["objects"])


def _record(service: ColorBibleService, film_id: str, shot: dict[str, Any], verdict: ShotCheck) -> None:
    if service.repo.get_film(film_id) is None:
        service.repo.upsert_film(Film(film_id=film_id, title=film_id))
    if service.repo.get_shot(shot["id"]) is None:
        service.repo.upsert_shot(ShotRecord(
            shot_id=shot["id"], film_id=film_id, shot_index=shot["number"], start_frame=shot["start"], end_frame=shot["end"],
            start_time=0.0, end_time=0.0,
        ))
    service.record_qc_event(QCEvent(
        event_id=f"qce_{uuid.uuid4().hex[:12]}", film_id=film_id, shot_id=shot["id"], shot_index=shot["number"],
        qc_status=verdict.status, failure_codes=[item.code for item in verdict.findings], metrics=verdict.metrics,
    ))


def _write_verdicts(manifest: Path, shots: list[dict[str, Any]], verdicts: list[ShotCheck]) -> None:
    """The check takes minutes, and the shot list may have been edited meanwhile: only the verdicts are
    added to the list as it is now, and only to shots that are still the same ones."""
    columns = {}
    for shot, verdict in zip(shots, verdicts):
        columns[tuple(shot["row"].get(key, "") for key in SAME_SHOT)] = {
            "qc_status": verdict.status,
            "qc_failure_codes": ";".join(item.code for item in verdict.findings),
            "qc_note": verdict.findings[0].text if verdict.findings else "",
            "qc_frame": str(shot["start"] + verdict.findings[0].frame) if verdict.findings else "",
        }
    source, fields, rows = read_manifest_details(manifest)
    for row in rows:
        row.update(columns.get(tuple(row.get(key, "") for key in SAME_SHOT), {}))
    write_manifest_details(manifest, source, fields + [key for key in COLUMNS if key not in fields], rows)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path in (args.manifest, args.colorized_video):
        if not path.is_file():
            print(f"Not found: {path}", file=sys.stderr)
            return 1
    info = colorize_video.video_info(args.colorized_video)
    rows = colorize_video.read_manifest(args.manifest)[1]
    plan, _transitions = colorize_video.film_plan(args.manifest, rows, int(info["frames"]), float(info["fps"]))
    service = ColorBibleService(db_path=args.color_bible_db) if args.color_bible_db else None
    try:
        shots = [
            {
                "number": number, "id": canonical_shot_id(args.film_id or args.manifest.stem, number), "row": row,
                "start": item["start"], "end": item["end"],
                "objects": objects_of_shot(
                    service, args.film_id, number, item["end"] - item["start"], lead_in(before, float(info["fps"])), args.masks_dir,
                ),
            }
            for number, before, row, item in zip(
                colorize_video.manifest_shot_numbers(args.manifest, rows), [None, *rows], rows, plan,
            )
        ]
        print(f"Checking the colours of {len(shots)} shot(s)", flush=True)
        verdicts: list[ShotCheck] = []
        with ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
            for shot, verdict in zip(shots, pool.map(partial(check, video=args.colorized_video, info=info), shots)):
                verdicts.append(verdict)
                reasons = " ".join(f"{item.text} (frame {shot['start'] + item.frame})" for item in verdict.findings)
                print(f"Checked shot {len(verdicts)}/{len(shots)}", flush=True)
                if reasons:
                    print(f"Shot {shot['number'] + 1}, {verdict.status}: {reasons}", flush=True)
                if args.record_db and service is not None and args.film_id:
                    _record(service, args.film_id, shot, verdict)
    finally:
        if service is not None:
            service.close()
    if args.update_manifest:
        _write_verdicts(args.manifest, shots, verdicts)
    counts = {status: sum(item.status == status for item in verdicts) for status in ("pass", "warn", "fail")}
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        report = {"summary": counts, "shots": [{"shot": shot["number"] + 1, "start": shot["start"], **item.to_dict()} for shot, item in zip(shots, verdicts)]}
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Colour check finished: {counts['pass']} fine, {counts['warn']} to look at, {counts['fail']} wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
