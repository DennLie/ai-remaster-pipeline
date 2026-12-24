from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if os.name == "nt":  # The package lets OpenCV open paths with an umlaut, which it cannot on Windows.
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    import ai_remaster_gui  # noqa: F401

_FFMPEG_DIR = ROOT / ".cache" / "tools" / "ffmpeg"
if _FFMPEG_DIR.is_dir() and str(_FFMPEG_DIR) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(_FFMPEG_DIR) + os.pathsep + os.environ.get("PATH", "")

# The single Qwen Image Edit model used everywhere we run Qwen (colour references, outpaint
# guide frames, and shot-change seed guides). Mirrors ai_remaster_gui.config.QWEN_IMAGE_EDIT_MODEL
# (the GUI and scripts are separate packages, so each keeps its own copy of the value).
QWEN_IMAGE_EDIT_MODEL = "qwen-image-edit-2511-Q4_K_M.gguf"


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def load_local_config() -> dict[str, str]:
    path = ROOT / ".ai_remaster_config.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        return {}
    return {str(key): str(value) for key, value in data.items() if value is not None}


def root_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


_LARGE_FILE = 16 * 1024 * 1024
_large_fingerprints: dict[tuple[str, int, int], str] = {}


def file_fingerprint(path: Path) -> dict[str, Any]:
    """Size, time and content hash. A large file that has not changed is read once per run:
    every shot signs the whole film it is cut from."""
    before = path.stat()
    known = (str(path.resolve()), before.st_size, before.st_mtime_ns)
    if known in _large_fingerprints:
        return {"size": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": _large_fingerprints[known]}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    if stat.st_size >= _LARGE_FILE and (stat.st_size, stat.st_mtime_ns) == known[1:]:
        _large_fingerprints[known] = digest.hexdigest()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}


def signature_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sig.json")


def _fingerprint_key(key: str) -> str:
    """The signature key that fingerprints the file named by `key` ("image" -> "image_fingerprint";
    outpaint's start guide pairs "guide_image" with "guide_fingerprint")."""
    return "guide_fingerprint" if key == "guide_image" else f"{key}_fingerprint"


# Shot-list columns that only the upscale stage reads. Editing them must not make any other
# stage's cached work look stale: re-colourising would re-encode the colourised film and so
# send everything downstream, CQ included, back to the start.
SHOT_LIST_UPSCALE_COLUMNS = frozenset({"upscale_strength", "cq_luma_only", "cq_guide_shots", "cq_anchor_chunk", "cq_skip"})


def _comparable(value: Any) -> Any:
    """A signature as it is matched, which is by content rather than by where files live:

    - mtime_ns is dropped: size+sha256 already prove identity, and project load rewrites
      identical bytes with fresh mtimes.
    - A file path is dropped when the same dict holds that file's sha256 fingerprint. Guides
      recovered from outside ARP's folder, plans renamed to the short artifact names, and project
      folders moved or reopened all change paths without changing a byte; matching on the path
      re-rendered every affected chunk anyway (a 20-second LTX chunk for an identical guide).
    - Upscale-only shot-list columns are dropped from signed shot-list rows ("row"), and the
      whole-file "manifest_fingerprint" is dropped: the rows it covers are signed one by one."""
    if isinstance(value, dict):
        comparable = {}
        for key, item in value.items():
            if key in {"mtime_ns", "color_reference_previous", "manifest_fingerprint", "color_bible_version"}:
                continue
            fingerprint = value.get(_fingerprint_key(key))
            if isinstance(item, str) and isinstance(fingerprint, dict) and fingerprint.get("sha256"):
                continue
            if key == "row" and isinstance(item, dict):
                # Color QC writes its verdict into the shot list; a verdict does not change a picture.
                item = {
                    column: cell for column, cell in item.items()
                    if column not in SHOT_LIST_UPSCALE_COLUMNS and not str(column).startswith("qc_")
                }
            comparable[key] = _comparable(item)
        return comparable
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    return value


def signature_matches(path: Path, signature: dict[str, Any]) -> bool:
    sig = signature_path(path)
    if not path.exists() or not sig.exists():
        return False
    try:
        # Match by content (see _comparable). Compare the signature as it would be stored: a
        # tuple reads back as a list, so comparing the raw dict made any tuple-valued signature
        # never match (finalize's source_rectangle re-encoded the outpainted video on every run).
        stored = json.loads(sig.read_text(encoding="utf-8-sig"))
        return _comparable(stored) == _comparable(json.loads(json.dumps(signature)))
    except Exception:
        return False


def stored_colours(ffmpeg: str, path: Path) -> str:
    """The colour matrix a video names, for example "bt709", or "" if it names none."""
    probe = subprocess.run(
        [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_space", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False)
    return probe.stdout.strip().strip(",").replace("unknown", "")


def picture_frames(path: Path, fps: float, estimate: int) -> int:
    """Frame count of the picture. Matroska stores none, so OpenCV multiplies the longest track, often the sound."""
    try:
        with path.open("rb") as file:       # working files are Matroska inside, whatever their name says
            if file.read(4) != b"\x1a\x45\xdf\xa3":
                return estimate
        probe = subprocess.run(
            [ffprobe_for(find_ffmpeg()), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=start_time:stream_tags=DURATION", "-of", "json", str(path)], capture_output=True, text=True, check=True)
        stream = json.loads(probe.stdout)["streams"][0]
        hours, minutes, seconds = stream["tags"]["DURATION"].split(":")
        length = int(hours) * 3600 + int(minutes) * 60 + float(seconds) - float(stream.get("start_time") or 0)
        return round(length * fps) or estimate
    except (OSError, subprocess.CalledProcessError, ValueError, LookupError):
        return estimate


WORKING_COLOURS = "smpte170m"      # what FFmpeg writes from RGB unless told otherwise


def delivery_colours(height: int) -> str:
    """The colour matrix that players take for granted at this picture height."""
    return "bt709" if height >= 720 else WORKING_COLOURS


def tag_colours(matrix: str) -> str:
    """FFmpeg filter that says how the colours are stored. Without it, players guess by the picture size."""
    return f"setparams=range=tv:colorspace={matrix}:color_primaries=bt709:color_trc=bt709"


def store_colours(matrix: str) -> str:
    """FFmpeg filters that store the colours with this matrix, converting them if they are not yet."""
    return f"scale=out_color_matrix={matrix}:out_range=tv,{tag_colours(matrix)}"


def video_info(path: Path) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, _frame = cap.read()
    cap.release()
    if width <= 0 or height <= 0 or frames <= 0 or not ok:
        raise RuntimeError(f"Video is not readable or has no frames: {path}")
    frames = picture_frames(path, fps or 24.0, frames)
    return {"width": width, "height": height, "fps": fps or 24.0, "frames": frames, "duration": frames / (fps or 24.0)}


def image_info(path: Path) -> dict[str, int]:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise RuntimeError(f"Image is not readable: {path}")
    height, width = image.shape[:2]
    return {"width": int(width), "height": int(height)}


def video_matches(
    path: Path,
    *,
    width: int | None = None,
    height: int | None = None,
    like: Path | None = None,
    duration_tolerance: float = 1.5,
    frame_tolerance: int = 3,
) -> bool:
    try:
        info = video_info(path)
        expected = video_info(like) if like else None
    except Exception:
        return False
    expected_width = width if width is not None else (expected["width"] if expected else None)
    expected_height = height if height is not None else (expected["height"] if expected else None)
    if expected_width is not None and info["width"] != expected_width:
        return False
    if expected_height is not None and info["height"] != expected_height:
        return False
    if expected:
        if abs(info["duration"] - expected["duration"]) > duration_tolerance:
            return False
        if abs(info["frames"] - expected["frames"]) > max(frame_tolerance, math.ceil(expected["fps"] * duration_tolerance)):
            return False
    return True


def image_matches(path: Path, *, like: Path | None = None, width: int | None = None, height: int | None = None) -> bool:
    try:
        info = image_info(path)
        expected = image_info(like) if like else None
    except Exception:
        return False
    expected_width = width if width is not None else (expected["width"] if expected else None)
    expected_height = height if height is not None else (expected["height"] if expected else None)
    return (expected_width is None or info["width"] == expected_width) and (expected_height is None or info["height"] == expected_height)


def resumable_output(path: Path, signature: dict[str, Any], *, video_like: Path | None = None, width: int | None = None, height: int | None = None, image_like: Path | None = None) -> bool:
    if not signature_matches(path, signature):
        return False
    if video_like or ((width is not None or height is not None) and path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}):
        return video_matches(path, like=video_like, width=width, height=height)
    if image_like or width is not None or height is not None:
        return image_matches(path, like=image_like, width=width, height=height)
    return True


def write_signature(path: Path, signature: dict[str, Any]) -> None:
    signature_path(path).write_text(json.dumps(signature, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def is_windows() -> bool:
    return os.name == "nt"


def end_process(process: subprocess.Popen) -> None:
    """End a program at once, with all that it has started.

    On Windows, FFmpeg from Chocolatey or Scoop is a small program that starts the real one, which would go on alone.
    """
    if process.poll() is not None:
        return
    if is_windows() and subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).returncode == 0:
        return
    process.kill()


def ffprobe_for(ffmpeg: str) -> str:
    path = Path(ffmpeg)
    return str(path.with_name("ffprobe.exe")) if path.suffix.lower() == ".exe" else "ffprobe"


# For a film that is read as raw pictures: number them instead of passing on their times. Where the sound begins a
# fraction of a picture before the picture (any film with AAC sound), FFmpeg would complain about every third one.
# That hides the messages that matter, and a process whose complaints nobody reads stands still.
NUMBERED = "setpts=N/FRAME_RATE/TB"

# Containers in which jumping to a time was measured to land on the right frame. MPEG-TS does not.
SEEKABLE = frozenset({".mkv", ".webm", ".mp4", ".m4v", ".mov"})


@functools.lru_cache(maxsize=16)
def _constant_frame_rate(ffmpeg: str, path: str, _size: int, _mtime_ns: int) -> tuple[Fraction, float] | None:
    """Frame rate and first timestamp, or None unless frame n lies at first + n / rate throughout.

    The rate a file states is no proof: a film with dropped frames states the same one.
    """
    probe = [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0"]
    try:
        stated = subprocess.run([*probe, "-show_entries", "stream=r_frame_rate", path], capture_output=True, text=True, check=True)
        rate = Fraction(stated.stdout.split()[0].strip(","))
        packets = subprocess.run([*probe, "-show_entries", "packet=pts_time", path], capture_output=True, text=True, check=True)
        times = sorted(float(line.split(",")[0]) for line in packets.stdout.split())
        if rate <= 0 or any(abs((time_ - times[0]) * float(rate) - number) > 0.3 for number, time_ in enumerate(times)):
            return None
        return rate, times[0]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, ZeroDivisionError):
        return None


def frame_range_input(ffmpeg: str, source: Path, start_frame: int, end_frame: int) -> tuple[list[str], str]:
    """Input options (up to and including the file) and the trim filter for frames [start, end).

    A trim alone decodes the film from its first frame, for each shot again. Where frames are
    evenly spaced, jump to shortly before the shot and pick the same frames by their time.
    """
    whole = ["-i", str(source)], f"trim=start_frame={start_frame}:end_frame={end_frame}"
    try:
        stat = source.stat()
    except OSError:
        return whole
    if start_frame < 100 or source.suffix.lower() not in SEEKABLE:
        return whole
    timing = _constant_frame_rate(ffmpeg, str(source), stat.st_size, stat.st_mtime_ns)
    if timing is None or start_frame / timing[0] < 3:
        return whole
    rate, first = timing
    # Cut halfway between two frames, so that rounded timestamps cannot fall on the other side.
    start, end = (first + float((frame - Fraction(1, 2)) / rate) for frame in (start_frame, end_frame))
    return ["-copyts", "-seek_timestamp", "1", "-ss", f"{start - 2:.6f}", "-i", str(source)], f"trim=start={start:.6f}:end={end:.6f}"


def find_ffmpeg(explicit: str | None = None) -> str:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    exe = "ffmpeg.exe" if is_windows() else "ffmpeg"
    candidates.extend([ROOT / ".cache" / "tools" / "ffmpeg" / exe, Path("ffmpeg")])
    if is_windows():
        candidates.append(Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"))
    for candidate in candidates:
        try:
            subprocess.run([str(candidate), "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return str(candidate)
        except Exception:
            continue
    raise FileNotFoundError("ffmpeg was not found. Run install_windows.bat/install script again or pass --ffmpeg.")


def copy_to_comfy_input(path: Path, comfy_dir: Path, subfolder: str) -> str:
    target_dir = comfy_dir / "input" / subfolder
    target_dir.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".mkv" and (rewritten := _for_models(path, target_dir)):
        return str(Path(subfolder) / rewritten.name).replace("\\", "/")
    target = target_dir / path.name
    # Same-named inputs from other chunk caches/projects collide here, so a matching size
    # alone is not proof the cached copy holds this file's content.
    if (
        not target.exists()
        or target.stat().st_size != path.stat().st_size
        or file_fingerprint(target)["sha256"] != file_fingerprint(path)["sha256"]
    ):
        shutil.copy2(path, target)
    return str(Path(subfolder) / target.name).replace("\\", "/")


def _for_models(film: Path, folder: Path) -> Path | None:
    """A copy that every ComfyUI can read, if this is one of ARP's films in AV1."""
    from intermediate_video import MODELS_READ, codec_args  # it reads this module too

    ffmpeg = find_ffmpeg()
    probe = [ffprobe_for(ffmpeg), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(film)]
    if subprocess.run(probe, capture_output=True, text=True).stdout.strip().strip(",") != "av1":
        return None
    target = folder / f"{film.stem}_{file_fingerprint(film)['sha256'][:12]}.mkv"
    if not target.exists():
        partial = target.with_suffix(".partial.mkv")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(film), "-map", "0:v:0", "-map", "0:a?", *codec_args("high", MODELS_READ), "-c:a", "copy", str(partial)], check=True)
        partial.replace(target)
    return target


def newest_output(
    files: list[Path],
    suffixes: set[str] | None = None,
    label: str = "output file",
    exist_attempts: int = 20,
    exist_delay: float = 0.25,
) -> Path:
    candidates = files
    if suffixes:
        wanted = {suffix.lower() for suffix in suffixes}
        candidates = [path for path in files if path.suffix.lower() in wanted]
    if not candidates:
        raise RuntimeError(f"ComfyUI completed but did not report a {label}.")
    for attempt in range(max(1, exist_attempts)):
        existing = [path for path in candidates if path.exists()]
        if existing:
            return max(existing, key=lambda path: path.stat().st_mtime_ns)
        if attempt < exist_attempts - 1:
            time.sleep(exist_delay)
    raise RuntimeError(f"ComfyUI reported {label}s, but none exist on disk after waiting: {candidates}")


def ensure_inherited_permissions(path: Path | str) -> None:
    """Ensure path inherits permissions from its parent directory on Windows.

    Prevents restrictive ACL inheritance breakage when staging directories
    or files are created or moved across privilege contexts (e.g., elevated
    sessions, same-volume renames). Leaves permissions on non-Windows
    platforms untouched.
    """
    if sys.platform != "win32":
        return
    try:
        p = Path(path)
        if not p.exists():
            return
        cmd = ["icacls", str(p), "/reset"]
        if p.is_dir():
            cmd.append("/t")
        subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


class staging_directory:
    """Context manager for staging directories that maintain parent ACL inheritance.

    Unlike tempfile.TemporaryDirectory (which uses mode 0o700, creating an explicit
    non-inheriting DACL on Windows that locks out non-elevated users if created in an
    elevated session), staging_directory creates folders with default permissions
    (CreateDirectoryW with NULL security attributes), ensuring newly generated
    artifacts inherit the workspace/parent folder ACLs and remain accessible to
    normal, non-elevated users.
    """

    def __init__(
        self,
        prefix: str = ".stage-",
        suffix: str = "",
        dir: Path | str | None = None,
        delete: bool = True,
    ) -> None:
        self.dir = Path(dir) if dir is not None else Path(tempfile.gettempdir())
        self.prefix = prefix
        self.suffix = suffix
        self.delete = delete
        self.path: Path | None = None

    def __enter__(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        for _ in range(100):
            token = uuid.uuid4().hex[:12]
            candidate = self.dir / f"{self.prefix}{token}{self.suffix}"
            try:
                candidate.mkdir(parents=False, exist_ok=False)
                self.path = candidate
                ensure_inherited_permissions(self.path)
                return self.path
            except FileExistsError:
                continue
        raise RuntimeError(f"Could not allocate staging directory under {self.dir}")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.delete and self.path is not None and self.path.exists():
            try:
                shutil.rmtree(self.path, ignore_errors=True)
            except Exception:
                pass


def replace_with_retry(source: Path, target: Path, label: str | None = None, attempts: int = 20, delay: float = 0.5) -> None:
    for attempt in range(attempts):
        try:
            source.replace(target)
            ensure_inherited_permissions(target)
            return
        except PermissionError:
            if attempt >= attempts - 1:
                raise
            if label:
                print(f"{label} is locked by another process; retrying in {delay:g}s ({attempt + 1}/{attempts})...", flush=True)
            time.sleep(delay)


def delete_with_retry(path: Path, attempts: int = 20, delay: float = 0.5) -> None:
    """Delete a working file. Windows refuses while a program that just ended or a virus scanner has it open; that must not end a long run."""
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt < attempts - 1:
                time.sleep(delay)
    print(f"{path.name} is still in use by another program and stays in {path.parent}.", flush=True)


def run_ffmpeg_with_progress(command: list[str], total_frames: int, label: str, interval: float = 2.0) -> None:
    """Run a long ffmpeg encode, printing "<label>: N% (frames, fps), ETA m:ss" as it goes.

    ARP's console hides ffmpeg's own carriage-return status lines, so a whole-clip encode
    would otherwise sit silent for many minutes and look hung. The GUI reads the same lines
    to drive the stage progress bar."""
    total = max(1, int(total_frames))
    command = [command[0], "-nostats", "-progress", "pipe:1", *command[1:]]
    started = time.monotonic()
    last_print = 0.0
    last_percent = -1
    frame = 0

    def report(final: bool = False) -> None:
        nonlocal last_print, last_percent
        percent = min(100, int(frame * 100 / total))
        now = time.monotonic()
        if percent == last_percent or (not final and now - last_print < interval):
            return
        elapsed = max(0.001, now - started)
        rate = frame / elapsed
        eta = format_duration((total - frame) / rate) if rate > 0 and frame < total else ("0:00" if frame >= total else "calculating")
        print(f"{label}: {percent}% ({frame}/{total} frames, {rate:.1f} fps), ETA {eta}", flush=True)
        last_print, last_percent = now, percent

    print(f"{label}: 0% (0/{total} frames), ETA calculating", flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    assert process.stdout is not None
    for line in process.stdout:
        key, _, value = line.strip().partition("=")
        if key == "frame":
            try:
                frame = int(value)
            except ValueError:
                continue
            report()
        elif key == "progress" and value == "end":
            report(final=True)
    returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def format_duration(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:d}:{secs:02d}"


def replace_unless_identical(partial: Path, target: Path, label: str | None = None) -> None:
    """Promote partial to target, but keep the existing target when it is identical so resume
    signatures that fingerprint it stay valid.

    Videos count as identical when their decoded frames are: Matroska stamps every file with
    a random segment ID, so re-splitting unchanged frames never gives the same bytes."""
    if target.exists():
        try:
            if file_fingerprint(partial)["sha256"] == file_fingerprint(target)["sha256"] or same_video_frames(partial, target):
                partial.unlink()
                return
        except OSError:
            pass
    replace_with_retry(partial, target, label)


VIDEO_SUFFIXES = {".mkv", ".mp4", ".mov", ".webm", ".avi"}


def same_video_frames(first: Path, second: Path) -> bool:
    """True when two video files decode to the same frames at the same timestamps."""
    if first.suffix.lower() not in VIDEO_SUFFIXES or second.suffix.lower() not in VIDEO_SUFFIXES:
        return False
    try:
        ffmpeg = find_ffmpeg()
        digests = []
        for path in (first, second):
            result = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "framemd5", "-"],
                capture_output=True, text=True, check=True,
            )
            digests.append([line for line in result.stdout.splitlines() if line and not line.startswith("#")])
        return bool(digests[0]) and digests[0] == digests[1]
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return False


def split_sidecar_path(target: Path) -> Path:
    return target.with_suffix(target.suffix + ".src.json")


def split_matches_source(target: Path, source_fingerprint: dict[str, Any]) -> bool:
    """True when target was split from a source with this content (size+sha256). Chunk caches
    are keyed by file name, so a source re-rendered under the same name must invalidate its
    split files or stale frames get reused by the per-chunk resume signatures."""
    if not target.exists():
        return False
    try:
        stored = json.loads(split_sidecar_path(target).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return stored.get("size") == source_fingerprint.get("size") and stored.get("sha256") == source_fingerprint.get("sha256")


def write_split_sidecar(target: Path, source: Path, source_fingerprint: dict[str, Any]) -> None:
    payload = {
        "source": root_relative(source),
        "size": source_fingerprint["size"],
        "sha256": source_fingerprint["sha256"],
    }
    split_sidecar_path(target).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def format_time(seconds: float) -> str:
    total_millis = int(round(seconds * 1000))
    total = total_millis // 1000
    millis = total_millis % 1000
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if millis:
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def safe_stem(path_text: str) -> str:
    stem = Path(path_text).stem.replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
