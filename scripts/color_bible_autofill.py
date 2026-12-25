#!/usr/bin/env python3
"""Fill the Color Bible: find recurring objects, or make the masks of accepted ones."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_remaster_gui import color_bible_autofill as autofill  # noqa: E402
from ai_remaster_gui.runtime_settings import load_settings  # noqa: E402


def say(text: str) -> None:
    print(text, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("find", "masks"))
    parser.add_argument("--manifest", default="", help="Shot list; default: the one chosen in ARP")
    parser.add_argument("--labels", default=autofill.DEFAULT_LABELS, help="What to look for, separated by commas; '*' means what the film itself shows, 'clothes' the clothes of each person, '-hat' no hats")
    parser.add_argument("--no-recognition", action="store_true", help="Use only masks and drawings that exist already")
    parser.add_argument("--drawn", default="", help="Look only for the object drawn under this name")
    args = parser.parse_args(argv)
    settings = load_settings()
    try:
        if args.task == "masks":
            track = autofill.installed_tracker(settings)
            say("Follow each object with SAM 2.1" if track else "SAM 2.1 is not installed: follow each object by the motion of the picture")
            failed = autofill.make_masks(settings, manifest=args.manifest, track=track, say=say)
            say("Masks are ready." if not failed else f"{failed} mask(s) could not be made; the Color Bible page names them.")
            return 0
        recognise = None if args.no_recognition or args.drawn else autofill.installed_recogniser(settings, say)
        found = autofill.find_objects(
            settings, labels=args.labels.split(","), recognise=recognise, drawn_only=args.drawn, manifest=args.manifest, say=say,
        )
        waiting = sum(item.status == "open" for item in found.proposals)
        say(f"{waiting} proposal(s) are waiting on the Color Bible page.")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Color Bible: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
