"""Make the finished film from the last working file, when no other step makes one.

A film that is only restored ends as a working file, in a format that few players and no distributor take.
This writes it in the chosen film format. Without one, picture and sound are copied into an MKV that also
holds the subtitles of the source film.
"""
from __future__ import annotations

import argparse
from fractions import Fraction

import film_format
import film_subtitles
from common import (delivery_colours, file_fingerprint, find_ffmpeg, replace_with_retry, resolve_path, resumable_output, root_relative,
                    run_ffmpeg_with_progress, store_colours, video_info, write_signature)
from stream_copy import count_video_packets, picture_seconds


def run(args: argparse.Namespace) -> int:
    source, output = resolve_path(args.input), resolve_path(args.output)
    if not source.is_file():
        raise FileNotFoundError(f"The restored film is missing: {source}")
    signature = {"tool": "film_file.py", "version": 1, "source": root_relative(source), "source_fingerprint": file_fingerprint(source), "film_format": args.film_format}
    ffmpeg = find_ffmpeg(args.ffmpeg)
    if not args.force and film_subtitles.reuse(ffmpeg, output, signature, args.subtitles, lambda signed: resumable_output(output, signed, video_like=source)):
        print(f"Reuse finished film: {output}", flush=True)
        return 0
    if args.dry_run:
        print(f"Would write {output} from {source}", flush=True)
        return 0
    info = video_info(source)
    if args.film_format:
        film_format.require(ffmpeg, args.film_format)
        # The clock counts pictures: a working file may start its picture a few milliseconds after the sound.
        rate = Fraction(info["fps"]).limit_denominator(1001)
        picture = ["-vf", f"settb={rate.denominator}/{rate.numerator},setpts=N,{store_colours(delivery_colours(info['height']))}", *film_format.codec_args(args.film_format)]
        rest = [*film_format.audio_args(args.film_format, film_format.sound_codec(ffmpeg, source)), *film_format.container_args(args.film_format)]
    else:
        picture, rest = ["-c:v", "copy"], ["-c:a", "copy"]
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    subtitles = film_subtitles.fitting(ffmpeg, args.subtitles, output)
    try:
        run_ffmpeg_with_progress([
            ffmpeg, "-y", "-i", str(source), *film_subtitles.input_args(subtitles), "-map", "0:v:0", "-map", "0:a?", *picture, *rest,
            *film_subtitles.output_args(ffmpeg, subtitles, 1), "-t", picture_seconds(info["frames"], info["fps"]), str(partial),
        ], info["frames"], "Writing the finished film")
    finally:
        film_subtitles.forget(subtitles)
    frames, expected = count_video_packets(ffmpeg, partial), count_video_packets(ffmpeg, source)
    if frames != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"The finished film came out with {frames} picture(s) instead of {expected}; it was not saved.")
    replace_with_retry(partial, output)
    write_signature(output, film_subtitles.noted(signature, args.subtitles))
    print(f"Wrote finished film: {output}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write the finished film from the last working file.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--film-format", choices=["", *film_format.FORMATS], default="", help="Without it, picture and sound are copied into an MKV.")
    parser.add_argument("--subtitles", default="", help="Subtitles of the source film for this part of it (see film_subtitles.py).")
    parser.add_argument("--ffmpeg", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
