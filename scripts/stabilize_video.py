#!/usr/bin/env python3
"""Scene-aware removal of gate weave using FFmpeg/libvidstab. Pans and tracking shots stay as they are.

The source is divided at detected shot boundaries before motion analysis.  Each shot gets its own
transform file, preventing a cut or dissolve from being interpreted as camera movement.  The
intermediate codec follows ARP's global Intermediate Stage Video setting.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import artifact_ids as aid
from common import ROOT, file_fingerprint, find_ffmpeg, frame_range_input, resolve_path, resumable_output, root_relative, write_signature
from generate_references import build_parser as shot_parser
from generate_references import detect_shots, probe_video, sample_video
from intermediate_video import canonical_profile, codec_args as intermediate_codec_args, container_args
from stream_copy import stream_format


DEFAULT_OUTPUT_ROOT = ROOT / "intermediate" / "stabilized"


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def stabilization_identity(source: Path, args: argparse.Namespace) -> dict[str, Any]:
    return aid.stabilize_identity(
        aid.film_name(source),
        smoothing=int(args.smoothing),
        max_shift=int(args.max_shift),
        max_angle=float(args.max_angle),
        zoom=float(args.zoom),
        shot_threshold=float(args.shot_threshold),
        min_shot_seconds=float(args.min_shot_seconds),
        scene_aware=not bool(args.single_shot),
        intermediate_profile=canonical_profile(args.intermediate_profile),
    )


def default_output(source: Path, args: argparse.Namespace) -> Path:
    return DEFAULT_OUTPUT_ROOT / aid.artifact_name(
        aid.source_word(aid.film_name(source)), "stabilized", stabilization_identity(source, args), "mkv"
    )


def browser_preview_path(output: Path) -> Path:
    return output.with_name(output.stem + "_preview.mp4")


def output_signature(source: Path, args: argparse.Namespace, shots: list[tuple[int, int]]) -> dict[str, Any]:
    return {
        "tool": "stabilize_video.py",
        "version": 2,
        "source": root_relative(source),
        "source_fingerprint": file_fingerprint(source),
        "identity": stabilization_identity(source, args),
        "shots": [[int(start), int(end)] for start, end in shots],
    }


def detect_shot_ranges(source: Path, shot_threshold: float, min_shot_seconds: float) -> tuple[Any, list[tuple[int, int]]]:
    """Use the same detector as Reference Generation so both phases agree about cuts."""
    info = probe_video(source)
    detector_args = shot_parser().parse_args(["--source-video", str(source)])
    detector_args.shot_threshold = clamp(float(shot_threshold), 0.001, 2.0)
    detector_args.min_shot_seconds = max(0.1, float(min_shot_seconds))
    detector_args.sample_seconds = 0.0
    # Stabilization needs only genuine discontinuous cuts. The reference detector's
    # long-window dissolve and anchor heuristics deliberately react to accumulated scene
    # change, which misclassifies a sustained pan and resets the transform mid-move.
    detector_args.anchor_threshold = 0.0
    detector_args.dissolve_threshold = 0.0
    samples = sample_video(source, info, detector_args)
    detected = detect_shots(samples, info, detector_args)
    ranges = [(int(shot.start_frame), int(shot.end_frame)) for shot in detected if shot.end_frame > shot.start_frame]
    return info, ranges or [(0, int(info.frame_count))]


def manifest_shot_ranges(path: Path, frame_count: int) -> list[tuple[int, int]]:
    """Read user-reviewed shot spans when the project already has a reference manifest."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    ranges: list[tuple[int, int]] = []
    for row in rows:
        if str(row.get("enabled", "true")).strip().lower() not in {"1", "true", "yes", "on"}:
            continue
        try:
            start = max(0, int(float(row.get("start_frame", "0") or 0)))
            end = min(frame_count, int(float(row.get("end_frame", str(frame_count)) or frame_count)))
        except (TypeError, ValueError):
            continue
        if end > start:
            ranges.append((start, end))
    ranges.sort()
    if not ranges or ranges[0][0] != 0 or ranges[-1][1] != frame_count:
        return []
    if any(left[1] != right[0] for left, right in zip(ranges, ranges[1:])):
        return []
    return ranges


def filter_path(filename: str) -> str:
    # Transform files live in the subprocess working directory, so only a safe basename is needed
    # in the FFmpeg filter expression (avoids Windows drive-letter/filter escaping problems).
    return filename.replace("\\", "/").replace("'", "\\'")


def run(command: list[str], *, cwd: Path, label: str) -> None:
    print(label, flush=True)
    result = subprocess.run(command, cwd=cwd, check=False)
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}.")


def encoder_args(profile: str, pix_fmt: str) -> list[str]:
    args = intermediate_codec_args(profile)
    if canonical_profile(profile) == "lossless" and pix_fmt:
        args.extend(["-pix_fmt", pix_fmt])
    return args


def read_motions(path: Path) -> list[tuple[float, float, float, bool]]:
    """Movement of the picture from frame to frame as libvidstab fitted it: x, y, angle, fallback fit."""
    if not path.is_file():
        return []
    motions = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.split()
            if line.startswith("#") or len(fields) < 6:
                continue
            motions.append((float(fields[1]), float(fields[2]), float(fields[3]), bool(int(float(fields[5])))))
    except (OSError, ValueError):
        return []
    return motions


def unreliable_motion_report(motions: list[tuple[float, float, float, bool]], frame_count: int) -> str:
    """Describe an unusable libvidstab global-motion fit, or return an empty string.

    The last field marks fits for which the robust estimator had to fall back.  A fallback by
    itself is harmless (the first frame always has one), but a large fallback transform is not: it
    spreads into neighbouring frames and makes an otherwise steady shot lurch.
    """
    if not motions:
        return "no motion could be measured"
    # The no-fields transform for frame zero is intentionally marked as a fallback.
    suspicious = [
        (x, y, angle)
        for x, y, angle, fallback in motions[1:]
        if fallback and (math.hypot(x, y) > 12.0 or abs(angle) > math.radians(0.75))
    ]
    extreme = [
        (x, y, angle)
        for x, y, angle in suspicious
        if math.hypot(x, y) > 32.0 or abs(angle) > math.radians(1.5)
    ]
    allowance = max(2, math.ceil(max(1, frame_count - 1) * 0.03))
    if not extreme and len(suspicious) < allowance:
        return ""
    worst_shift = max((math.hypot(x, y) for x, y, _angle in suspicious), default=0.0)
    worst_angle = max((math.degrees(abs(angle)) for _x, _y, angle in suspicious), default=0.0)
    return (
        f"{len(suspicious)} unreliable frame fit(s), worst translation {worst_shift:.1f}px, "
        f"worst rotation {worst_angle:.2f} degrees"
    )


def steady_path(path: np.ndarray, radius: int) -> np.ndarray:
    """The camera move without the weave: for each frame a parabola through the frames around it.

    Where a move starts or stops, a parabola through one side of that moment fits far better.
    """
    count = len(path)
    if count < 5:
        return path.copy()
    fits = []
    for size in sorted({min(2 * radius + 1, count), min(max(radius + 1, 5), count)}, reverse=True):
        spans = np.lib.stride_tricks.sliding_window_view(path, size)
        powers = np.vander(np.linspace(-1, 1, size), 3)
        curves = spans @ np.linalg.pinv(powers).T @ powers.T
        fits.append((size, curves, ((curves - spans) ** 2).sum(axis=1) / (size - 3)))
    steady = np.empty(count)
    for frame in range(count):
        size, curves, errors = fits[0]
        first = min(max(frame - radius, 0), count - size)
        steady[frame] = curves[first, frame - first]
        best = 0.15 * errors[first]
        for size, curves, errors in fits:
            low, high = max(0, frame - size + 1), min(frame, count - size)
            first = low + int(np.argmin(errors[low:high + 1]))
            if errors[first] < best:
                best = errors[first]
                steady[frame] = curves[first, frame - first]
    return steady


def corrections(motions: list[tuple[float, float, float, bool]], args: argparse.Namespace) -> np.ndarray:
    """Shift and rotation per frame that take out the weave, within what the zoom hides.

    Without zoom nothing is hidden: the picture keeps its full size and shows black edges as it moves.
    """
    path = np.cumsum(np.array([motion[:3] for motion in motions]), axis=0)
    fix = path - np.stack([steady_path(column, int(args.smoothing)) for column in path.T], axis=1)
    width, height, zoom = args._width, args._height, float(args.zoom) / 100
    most = math.radians(float(args.max_angle)) or math.pi
    if zoom:
        most = min(most, zoom * min(width, height) / max(width, height) / 3)
    fix[:, 2] = np.clip(fix[:, 2], -most, most)
    corner = np.sin(np.abs(fix[:, 2]))
    for axis, size, across in ((0, width, height), (1, height, width)):
        most = np.full(len(fix), float(args.max_shift) or np.inf)
        if zoom:
            most = np.minimum(most, np.maximum(0, (size * zoom - across * corner) / 2 - 1))
        fix[:, axis] = np.clip(fix[:, axis], -most, most)
    return fix


def probe_streams(ffmpeg: str, source: Path) -> dict[str, Any]:
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe" if Path(ffmpeg).suffix.lower() == ".exe" else "ffprobe"))
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=index,codec_type,pix_fmt", "-of", "json", str(source)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout or "{}").get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    return {
        "pix_fmt": str(video.get("pix_fmt") or ""),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
    }


def stabilization_pix_fmt(pix_fmt: str) -> str:
    # FFV1 supports the common planar/RGB formats used by archive sources. Hardware and palette
    # formats do not describe a useful lossless delivery format, so fall back conservatively.
    if not pix_fmt or pix_fmt.startswith(("cuda", "d3d", "vaapi", "qsv", "pal")):
        return "yuv422p10le"
    if pix_fmt.startswith(("gbr", "rgb", "bgr", "gray")):
        if "16" in pix_fmt or "12" in pix_fmt:
            return "yuv444p12le"
        if "10" in pix_fmt:
            return "yuv444p10le"
        return "yuv444p"
    return pix_fmt


def stabilize_shot(
    ffmpeg: str,
    source: Path,
    work_dir: Path,
    index: int,
    start: int,
    end: int,
    fps: float,
    args: argparse.Namespace,
    pix_fmt: str,
) -> Path:
    frames = max(1, end - start)
    tracking_name = f"shot_{index:04d}_tracking.trf"
    transform_name = f"shot_{index:04d}.trf"
    chunk = work_dir / f"shot_{index:04d}.mkv"
    source_input, trim = frame_range_input(ffmpeg, source, start, end)
    source_input = [*source_input, "-map", "0:v:0"]
    trim = f"{trim},setpts=PTS-STARTPTS,format={pix_fmt}"
    shape = getattr(args, "_shape", "1")  # of a picture point; the movement filter forgets it
    detect = (
        f"{trim},vidstabdetect=result='{filter_path(tracking_name)}':"
        "shakiness=5:accuracy=15:stepsize=6:mincontrast=0.08"
    )
    run(
        [ffmpeg, "-hide_banner", "-y", *source_input, "-vf", detect, "-an", "-f", "null", "-"],
        cwd=work_dir,
        label=f"Shot {index + 1}: analysing frames {start}-{end - 1}",
    )
    # libvidstab fits the movement of the whole shot before its first frame and writes it down.
    motion_report = work_dir / "global_motions.trf"
    motion_report.unlink(missing_ok=True)
    measure = f"{trim},vidstabtransform=input='{filter_path(tracking_name)}':smoothing=0:optzoom=0:debug=1"
    run(
        [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", *source_input, "-vf", measure,
         "-frames:v", "1", "-an", "-f", "null", "-"],
        cwd=work_dir,
        label=f"Shot {index + 1}: measuring camera movement",
    )
    motions = read_motions(motion_report)
    unreliable = unreliable_motion_report(motions, frames)
    transform = (
        f"{trim},vidstabtransform=input='{filter_path(transform_name)}':smoothing=0:relative=0:crop=black:"
        f"optzoom=0:zoom={float(args.zoom):.4f}:interpol=bicubic,"
        f"fps={fps:.10f},setsar={shape}"
    )
    if unreliable:
        print(
            f"Shot {index + 1}: motion tracking is unreliable ({unreliable}); "
            "preserving the original shot instead of applying false camera movement.",
            flush=True,
        )
        video_filter, label = f"{trim},fps={fps:.10f},setsar={shape}", "writing safe unstabilized fallback"
        (work_dir / transform_name).touch()
    else:
        (work_dir / transform_name).write_text(
            "".join(f"{frame} {x:.6f} {y:.6f} {angle:.8f} 0 0\n" for frame, (x, y, angle) in enumerate(corrections(motions, args))),
            encoding="utf-8",
        )
        video_filter, label = transform, f"stabilizing {frames} frames"
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", *source_input, "-vf", video_filter,
            "-an", "-fps_mode", "cfr", "-r", f"{fps:.10f}",
            *encoder_args(args.intermediate_profile, pix_fmt), *container_args(str(chunk), args.intermediate_profile), str(chunk),
        ],
        cwd=work_dir,
        label=f"Shot {index + 1}: {label}",
    )
    if hasattr(args, '_scene_reports'):
        args._scene_reports.append({'start': start, 'end': end,
            'status': 'fallback' if unreliable else 'stabilized', 'reason': unreliable,
            'tracking_report_available': motion_report.is_file()})
    if hasattr(args, '_geometry_scenes'):
        from stabilization_footprint import replay
        geometry = {'start': start, 'end': end, 'zoom': 0.0 if unreliable else float(f'{args.zoom:.4f}')}
        try:
            geometry.update(replay(ffmpeg, work_dir, index, frames, args._width, args._height,
                fps, transform, bool(unreliable)))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            geometry['error'] = str(exc)
            print(f'Shot {index + 1}: footprint unavailable: {exc}', flush=True)
        args._geometry_scenes.append(geometry)
    return chunk


def concat_chunks(ffmpeg: str, source: Path, chunks: list[Path], output: Path, work_dir: Path, has_audio: bool) -> None:
    concat_file = work_dir / "shots.txt"
    concat_file.write_text(
        "".join(f"file '{chunk.as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for chunk in chunks),
        encoding="utf-8",
    )
    video_only = work_dir / ("stabilized.mov" if output.suffix.lower() == ".mov" else "stabilized.mkv")
    run(
        [ffmpeg, "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c:v", "copy", "-an", str(video_only)],
        cwd=work_dir,
        label="Joining stabilized shots",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial" + output.suffix)
    partial.unlink(missing_ok=True)
    if has_audio:
        run(
            [
                ffmpeg, "-hide_banner", "-y", "-i", str(video_only), "-i", str(source),
                # The stabilized stream is authoritative. ``-shortest`` can discard its final
                # frame when the source audio and the per-shot MKV time bases round differently.
                "-map", "0:v:0", "-map", "1:a?", "-c", "copy", str(partial),
            ],
            cwd=work_dir,
            label="Restoring source audio",
        )
    else:
        shutil.copy2(video_only, partial)
    partial.replace(output)


def ensure_browser_preview(ffmpeg: str, output: Path) -> Path:
    preview = browser_preview_path(output)
    if preview.is_file() and preview.stat().st_mtime_ns >= output.stat().st_mtime_ns:
        print(f"Reuse stabilization browser preview: {preview}", flush=True)
        return preview
    preview.parent.mkdir(parents=True, exist_ok=True)
    partial = preview.with_name(preview.stem + ".partial" + preview.suffix)
    partial.unlink(missing_ok=True)
    run(
        [
            ffmpeg, "-hide_banner", "-y", "-i", str(output), "-map", "0:v:0", "-an",
            "-vf", "scale=w='min(1280,iw)':h=-2:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", str(partial),
        ],
        cwd=output.parent,
        label="Creating stabilization browser preview",
    )
    partial.replace(preview)
    return preview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scene-aware archive-film stabilization with FFmpeg/libvidstab.")
    parser.add_argument("--source", required=True, help="Input video. Relative paths resolve from the repository root.")
    parser.add_argument("--output", type=Path, help="Output path. Defaults to intermediate/stabilized.")
    parser.add_argument("--smoothing", type=int, default=12, help="Movement that swings within this many frames counts as weave (1-1000).")
    parser.add_argument("--max-shift", type=int, default=48, help="Maximum translation correction in pixels, never beyond the zoom margin; 0 sets no further limit.")
    parser.add_argument("--max-angle", type=float, default=3.0, help="Maximum rotation correction in degrees, never beyond the zoom margin; 0 sets no further limit.")
    parser.add_argument("--zoom", type=float, default=3.0, help="Fixed safety zoom percentage used to hide transformed edges.")
    parser.add_argument("--shot-threshold", type=float, default=0.075, help="Shot detector sensitivity threshold.")
    parser.add_argument("--min-shot-seconds", type=float, default=1.0, help="Minimum detected shot length.")
    parser.add_argument("--single-shot", action="store_true", help="Treat the entire clip as one continuous camera move and do not reset stabilization at detected cuts.")
    parser.add_argument("--intermediate-profile", choices=("low", "medium", "high", "lossless"), default="high")
    parser.add_argument("--shot-manifest", type=Path, help="Optional user-reviewed reference manifest whose frame spans override automatic detection.")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main_with_args(args: argparse.Namespace) -> int:
    source = resolve_path(args.source)
    if not source.is_file():
        raise FileNotFoundError(f"Stabilization source was not found: {source}")
    args.smoothing = int(clamp(int(args.smoothing), 1, 1000))
    args.max_shift = int(clamp(int(args.max_shift), 0, 500))
    args.max_angle = clamp(float(args.max_angle), 0.0, 180.0)
    args.zoom = clamp(float(args.zoom), 0.0, 20.0)
    output = resolve_path(args.output) if args.output else default_output(source, args)

    manifest = resolve_path(args.shot_manifest) if args.shot_manifest else None
    if args.single_shot:
        info = probe_video(source)
        shots = [(0, int(info.frame_count))]
        print(f"Continuous-shot mode: tracking all {info.frame_count} frames without transform resets.", flush=True)
    elif manifest and manifest.is_file():
        print(f"Analysing shot boundaries: {source}", flush=True)
        info = probe_video(source)
        shots = manifest_shot_ranges(manifest, int(info.frame_count))
        if shots:
            print(f"Using {len(shots)} user-reviewed shot span(s) from: {manifest}", flush=True)
        else:
            print(f"Shot manifest did not cover the source exactly; falling back to automatic detection: {manifest}", flush=True)
            info, shots = detect_shot_ranges(source, args.shot_threshold, args.min_shot_seconds)
    else:
        print(f"Analysing shot boundaries: {source}", flush=True)
        info, shots = detect_shot_ranges(source, args.shot_threshold, args.min_shot_seconds)
    signature = output_signature(source, args, shots)
    print(
        f"Video: {info.width}x{info.height}, {info.fps:.6g} fps, {info.frame_count} frames; "
        f"detected {len(shots)} shot(s).",
        flush=True,
    )
    if not args.force and resumable_output(output, signature, video_like=source):
        print(f"Reuse stabilized video: {output}", flush=True)
        ensure_browser_preview(find_ffmpeg(args.ffmpeg), output)
        return 0
    if args.dry_run:
        for index, (start, end) in enumerate(shots):
            print(f"Shot {index + 1}: frames {start}-{end - 1}", flush=True)
        print(f"Dry run; would write: {output}", flush=True)
        return 0

    ffmpeg = find_ffmpeg(args.ffmpeg)
    streams = probe_streams(ffmpeg, source)
    args._scene_reports = []
    args._geometry_scenes = []
    args._width, args._height = info.width, info.height
    args._shape = stream_format(ffmpeg, source)[5].replace(":", "/")
    pix_fmt = stabilization_pix_fmt(streams["pix_fmt"])
    cache_root = ROOT / ".cache" / "stabilize"
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{aid.source_word(source.name)}_", dir=cache_root) as temp_text:
        work_dir = Path(temp_text)
        chunks = [
            stabilize_shot(ffmpeg, source, work_dir, index, start, end, info.fps, args, pix_fmt)
            for index, (start, end) in enumerate(shots)
        ]
        concat_chunks(ffmpeg, source, chunks, output, work_dir, bool(streams["has_audio"]))
        from stabilization_footprint import publish
        try:
            publish(output, signature, args._geometry_scenes, info.width, info.height, work_dir, ffmpeg)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f'Footprint report unavailable: {exc}', flush=True)

    report_path = output.with_suffix(output.suffix + '.scenes.json')
    report_temp = report_path.with_suffix('.json.tmp')
    report_temp.write_text(json.dumps({'signature': signature, 'output_fingerprint': file_fingerprint(output),
        'scenes': args._scene_reports}, indent=2) + '\n', encoding='utf-8')
    report_temp.replace(report_path)
    write_signature(output, signature)
    ensure_browser_preview(ffmpeg, output)
    print(f"Wrote stabilized video: {output}", flush=True)
    return 0


def main() -> int:
    return main_with_args(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
