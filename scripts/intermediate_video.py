from __future__ import annotations

"""Shared open-codec profiles for files that remain in the processing chain."""

import functools
import subprocess
import tempfile
from pathlib import Path

INTERMEDIATE_PROFILES = ("low", "medium", "high", "lossless")

_LEGACY_PROFILES = {
    "h264_standard": "low",
    "h264_high": "high",
    "hevc_high": "high",
    "hevc_lossless": "lossless",
}


def migrate_profile_name(profile: str | None) -> str:
    value = str(profile or "high").strip().lower()
    return _LEGACY_PROFILES.get(value, value)


def canonical_profile(profile: str | None) -> str:
    value = migrate_profile_name(profile)
    return value if value in INTERMEDIATE_PROFILES else "high"


# What the settings below cost and lose was measured with two versions of FFmpeg: docs/working-files-measured.md.
# A keyframe this often: a single picture is found soon, and exchanging scenes in a film leaves little to write anew.
# In AV1 there are twice as many, because it takes longer to get from a keyframe to a picture.
KEYFRAME_EVERY = 48
_AV1_CRF = {"low": "30", "medium": "22", "high": "12"}
_VP9_CRF = {"low": "36", "medium": "27", "high": "18"}
WORKING_CODECS = {"av1": "libaom-av1", "vp9": "libvpx-vp9", "ffv1": "ffv1"}
# What a model is given. ComfyUI brings an OpenCV of its own, which may be too old for AV1. And a render is made again
# if the piece of film it was made from is not the same to the byte: hours of work would be lost by writing it in another way.
MODELS_READ = "vp9"


@functools.lru_cache(maxsize=None)
def av1_works() -> bool:
    """True if FFmpeg on this computer writes AV1 and OpenCV reads it. Neither says so by its version, so it is tried once."""
    try:
        import cv2

        from common import find_ffmpeg
        with tempfile.TemporaryDirectory(prefix="arp_av1_") as folder:
            film = Path(folder) / "try.mkv"
            subprocess.run(
                [find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64:r=24:d=0.1", *codec_args("high", "av1"), str(film)],
                check=True, capture_output=True, timeout=60,
            )
            reader = cv2.VideoCapture(str(film))
            found, picture = reader.read()
            reader.release()
            return bool(found) and abs(float(picture.mean()) - 128) < 8
    except Exception:  # noqa: BLE001 - whatever is missing, VP9 is there
        return False


def codec_args(profile: str | None, codec: str = "") -> list[str]:
    """Return a scale-independent Matroska working codec.

    AV1 is used for the three lossy profiles, or VP9 where AV1 does not work, and FFV1 v3 for lossless.
    ``codec`` asks for one of the WORKING_CODECS, for a file that has to be like another one or is read
    by a program that may not know AV1. No path uses HEVC/x265. CRF is preferable to a fixed bitrate here:
    a 704p model input and a 4K intermediate receive comparable visual quality without either starving
    the larger frame or wasting space on the smaller one.
    """

    selected = canonical_profile(profile)
    if selected == "lossless" or codec == "ffv1":
        return [
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1",
            "-g", "1", "-slicecrc", "1",
        ]
    if codec == "av1" or not codec and av1_works():
        # Without tiles, which small pictures cannot have. Rows side by side keep the cores nearly as busy.
        way = ["-c:v", "libaom-av1", "-crf", _AV1_CRF[selected], "-b:v", "0", "-usage", "realtime", "-cpu-used", "8", "-g", str(KEYFRAME_EVERY // 2)]
    else:
        # Never the realtime mode of libvpx: from FFmpeg 9.1 on it is 5 dB worse, and smooth areas are off.
        way = ["-c:v", "libvpx-vp9", "-crf", _VP9_CRF[selected], "-b:v", "0", "-deadline", "good", "-cpu-used", "4", "-tile-columns", "2", "-g", str(KEYFRAME_EVERY)]
    return [*way, "-row-mt", "1", "-pix_fmt", "yuv420p10le"]


# ARP re-encodes every ComfyUI render into the working codec, so lossy profiles save
# those renders a step above their own quality and the profile's encode stays the
# only visible generation loss.
_COMFY_H264_CRF = {"low": 20, "medium": 16, "high": 12}


def comfy_video_combine_inputs(profile: str | None) -> dict[str, object]:
    """VHS_VideoCombine format inputs for a ComfyUI render that feeds the processing chain."""

    selected = canonical_profile(profile)
    if selected == "lossless":
        return {
            "format": "video/ffv1-mkv", "level": "3", "coder": "1", "context": "1",
            "gop_size": 1, "slices": "16", "slicecrc": "1", "pix_fmt": "bgra",
        }
    return {"format": "video/h264-mp4", "pix_fmt": "yuv420p10le", "crf": _COMFY_H264_CRF[selected]}


_VHS_ENCODER_INPUTS = {
    "format", "pix_fmt", "crf", "bitrate", "megabit",
    "level", "coder", "context", "gop_size", "slices", "slicecrc",
}


def vhs_inputs_for_profile(inputs: dict, profile: str | None) -> dict:
    """Replace a VHS_VideoCombine API node's encoder settings with the profile's."""

    kept = {key: value for key, value in inputs.items() if key not in _VHS_ENCODER_INPUTS}
    return {**kept, **comfy_video_combine_inputs(profile)}


def existing_comfy_render(path: Path) -> Path:
    """A cached ComfyUI render is .mkv (lossless profile) or .mp4 (lossy profiles, older caches)."""

    other = path.with_suffix(".mp4" if path.suffix.lower() == ".mkv" else ".mkv")
    return other if not path.exists() and other.exists() else path


def container_args(path: str, profile: str | None) -> list[str]:
    # Force Matroska even for legacy cache filenames whose suffix predates the
    # profile migration. Newly created user-visible intermediates use .mkv.
    return ["-f", "matroska"]


def extension(_profile: str | None = None) -> str:
    return "mkv"


def audio_codec_args(profile: str | None, *, bitrate: str = "192k") -> list[str]:
    if canonical_profile(profile) == "lossless":
        return ["-c:a", "flac"]
    return ["-c:a", "libopus", "-b:a", bitrate]
