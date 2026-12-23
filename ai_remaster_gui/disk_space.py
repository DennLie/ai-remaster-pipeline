"""A film in work takes tens or hundreds of gigabytes. A full disk breaks files in ways that show up much later."""

from __future__ import annotations

import shutil

from .paths import ROOT

TO_START = 5.0  # gigabytes that must be free before a step begins
TO_CONTINUE = 1.0


def shortage(needed: float) -> str:
    """Empty, or why there is not enough room on the drive that holds the working files."""
    folder = ROOT / "intermediate"
    try:
        free = shutil.disk_usage(folder if folder.exists() else ROOT).free / 1e9
    except OSError:
        return ""
    if free >= needed:
        return ""
    return f"The disk is almost full: {free:.1f} GB are left where ARP keeps its working files ({folder}). Make room, for example on Cached Files."
