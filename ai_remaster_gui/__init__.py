"""Web GUI for the AI remaster pipeline."""

import contextlib
import os

if os.name == "nt":
    with contextlib.suppress(ImportError):  # an environment without OpenCV has no use for it
        from . import opencv_paths

        opencv_paths.install()
