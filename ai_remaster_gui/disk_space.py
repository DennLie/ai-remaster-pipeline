"""A film in work takes tens or hundreds of gigabytes. A full disk breaks files in ways that show up much later."""

from __future__ import annotations

import shutil
from pathlib import Path

from .paths import ROOT

TO_START = 5.0  # gigabytes that must be free before a step begins
TO_CONTINUE = 1.0


def free(path: Path) -> float | None:
    """Gigabytes that are free where this file or folder is, or would be made."""
    place = next((folder for folder in (path, *path.parents) if folder.exists()), ROOT)
    try:
        return shutil.disk_usage(place).free / 1e9
    except OSError:
        return None


def shortage(needed: float) -> str:
    """Empty, or why there is not enough room on the drive that holds the working files."""
    folder = ROOT / "intermediate"
    left = free(folder)
    if left is None or left >= needed:
        return ""
    return f"The disk is almost full: {left:.1f} GB are left where ARP keeps its working files ({folder}). Make room, for example on Cached Files."
