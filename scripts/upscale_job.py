"""Upscale a film with SeedVR2 in ComfyUI, without the page: start, status, cancel.

    python scripts/upscale_job.py start --input film.mp4 --comfy-url http://127.0.0.1:8189
    python scripts/upscale_job.py status 1
    python scripts/upscale_job.py cancel 1

Made for a computer that runs a second ComfyUI for something else. The address is always given, port
8188 is refused, and only the given address is ever asked (see comfy_guard.py). The command does not
start ComfyUI, unloads no models, downloads nothing, and cancels only its own work.

Every call prints one JSON object. "ok" says whether the call worked; the exit code is 0 or 2.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import comfy_guard
from common import ROOT, load_local_config, replace_with_retry, resolve_path

sys.path.insert(0, str(ROOT))
from ai_remaster_gui.process_utils import terminate_process_tree, upscale_chunk_progress  # noqa: E402

MODEL = "seedvr2_ema_3b_fp16.safetensors"
NODES = ("VHS_LoadVideo", "VHS_VideoCombine", "SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler")
JOBS = Path(os.environ.get("ARP_UPSCALE_JOBS") or ROOT / ".cache" / "upscale_jobs")
FINISHED = {"done", "failed", "cancelled"}
SILENT_SECONDS = 60  # after this long without a sign of life a job counts as dead


class Refused(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        raise Refused("bad_arguments", message)


# Job folder: job.json (written once by start), state.json (by the supervisor), prompts.txt
# (what was sent to ComfyUI), cancel (exists once cancelling was asked for), log.txt.

def read_json(path: Path) -> dict[str, Any]:
    for _attempt in range(5):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (PermissionError, ValueError):  # Windows, while the file is being replaced
            time.sleep(0.1)
    return {}


def write_json(path: Path, value: dict[str, Any]) -> None:
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    replace_with_retry(partial, path)


def write_state(folder: Path, state: str, message: str = "") -> None:
    write_json(folder / "state.json", {"state": state, "message": message, "updated": time.time()})


def sent_prompts(folder: Path) -> tuple[set[str], set[str]]:
    try:
        lines = (folder / "prompts.txt").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return set(), set()
    pairs = [line.split() for line in lines if len(line.split()) == 2]
    return {prompt for prompt, _client in pairs}, {client for _prompt, client in pairs}


def current_state(folder: Path) -> dict[str, Any]:
    """state.json, or what follows from a job whose supervisor is silent."""
    state = read_json(folder / "state.json")
    if state.get("state") in FINISHED:
        return state
    try:
        seen = state.get("updated") or folder.stat().st_mtime
    except FileNotFoundError:
        seen = 0
    if time.time() - seen > SILENT_SECONDS:
        return {"state": "failed", "message": "The job ended without a result, for example because the computer was restarted.", "dead": True}
    return state or {"state": "starting", "message": ""}


def job_folders() -> list[Path]:
    if not JOBS.is_dir():
        return []
    return sorted((path for path in JOBS.iterdir() if path.name.isdigit() and path.is_dir()), key=lambda path: int(path.name))


def job_folder(number: str | None) -> Path:
    folders = job_folders()
    if number is None:
        if folders:
            return folders[-1]
        raise Refused("unknown_job", "No job has been started yet.")
    for folder in folders:
        if number.isdigit() and int(folder.name) == int(number):
            return folder
    raise Refused("unknown_job", f"There is no job {number}.")


def report(folder: Path) -> dict[str, Any]:
    state = current_state(folder)
    job = read_json(folder / "job.json")
    result = {"job": int(folder.name), "state": state["state"], "percent": 0, "message": state.get("message", ""), "output": job.get("output", ""), "log": str(folder / "log.txt")}
    if state["state"] == "done":
        result["percent"] = 100
    else:
        try:
            progress = upscale_chunk_progress((folder / "log.txt").read_text(encoding="utf-8", errors="replace"))
        except FileNotFoundError:
            return result
        if progress["total"]:
            result["percent"] = min(99, int(100 * (progress["done"] + progress["active_percent"] / 100) / progress["total"]))
    return result


# --- start -----------------------------------------------------------------------------------------

def _argument(argv: list[Any], name: str) -> str | None:
    for index, item in enumerate(argv):
        if item == name and index + 1 < len(argv):
            return str(argv[index + 1])
        if str(item).startswith(name + "="):
            return str(item).split("=", 1)[1]
    return None


def check_comfy(url: str, comfy_dir: Path, output_root: str) -> Path:
    """Refuse everything that would only fail later or touch others. Returns ComfyUI's output folder."""
    from model_paths import resolve_comfy_model_path
    from upscale_video import default_from_spec

    try:
        stats = comfy_guard.request(url, "/system_stats")
        queue = comfy_guard.request(url, "/queue")
        nodes = comfy_guard.request(url, "/object_info", timeout=60)
    except (OSError, ValueError) as exc:
        raise Refused("comfy_unreachable", f"ComfyUI does not answer at {url} ({exc}). This command does not start it.") from exc
    if not all(isinstance(answer, dict) for answer in (stats, queue, nodes)):
        raise Refused("comfy_unreachable", f"{url} answers, but not like ComfyUI.")

    argv = (stats.get("system") or {}).get("argv") or []
    if argv and (_argument(argv, "--port") or str(comfy_guard.PROTECTED_PORT)) == str(comfy_guard.PROTECTED_PORT):
        raise Refused("protected_port", f"{url} leads to the ComfyUI on port {comfy_guard.PROTECTED_PORT}, which is protected. No work was sent.")
    if queue.get("queue_running") or queue.get("queue_pending"):
        raise Refused("comfy_busy", f"ComfyUI at {url} is working on something else. Try again when it is finished.")
    if missing := [name for name in NODES if name not in nodes]:
        raise Refused("nodes_missing", f"ComfyUI at {url} has no {', '.join(missing)}. Nothing was installed.")

    # The nodes would download a missing model by themselves, so look before they do.
    spec = (nodes["SeedVR2LoadVAEModel"].get("input", {}).get("required") or {}).get("model")
    vae = default_from_spec(spec) or "ema_vae_fp16.safetensors"
    for name in (MODEL, str(vae)):
        if not any(resolve_comfy_model_path(comfy_dir, f"models/{folder}/{name}").is_file() for folder in ("SEEDVR2", "seedvr2")):
            raise Refused("model_missing", f"{name} is not in {comfy_dir / 'models' / 'SEEDVR2'}. Nothing was downloaded.")

    base = _argument(argv, "--base-directory")
    base_dir = comfy_dir / base if base else comfy_dir
    input_dir = comfy_dir / (_argument(argv, "--input-directory") or base_dir / "input")
    if input_dir.resolve() != (comfy_dir / "input").resolve():
        raise Refused("comfy_folder", f"ComfyUI at {url} reads its input from {input_dir}, not from {comfy_dir / 'input'}.")
    results = resolve_path(output_root) if output_root else comfy_dir / (_argument(argv, "--output-directory") or base_dir / "output")
    if not results.is_dir():
        raise Refused("comfy_folder", f"The output folder of ComfyUI was not found: {results}. Give it with --comfy-output.")
    return results


def new_job() -> Path:
    """A folder with the next free number. Of two jobs started together, the later number gives way."""
    JOBS.mkdir(parents=True, exist_ok=True)
    while True:
        folders = job_folders()
        folder = JOBS / str(int(folders[-1].name) + 1 if folders else 1)
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        for other in job_folders():
            if int(other.name) < int(folder.name) and current_state(other)["state"] not in FINISHED:
                folder.rmdir()
                raise Refused("job_running", f"Job {other.name} is still running. Only one runs at a time.")
        return folder


def start(args: argparse.Namespace) -> dict[str, Any]:
    try:
        url = comfy_guard.checked_url(args.comfy_url)
    except ValueError as exc:
        raise Refused("protected_port" if f"Port {comfy_guard.PROTECTED_PORT} " in str(exc) else "bad_address", str(exc)) from exc
    try:
        comfy_guard.install(url)
    except OSError as exc:
        raise Refused("bad_address", f"The address {url} was not found.") from exc

    from common import video_info
    from upscale_video import default_output, fit_dimensions

    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        raise Refused("input_missing", f"The film was not found: {source}")
    try:
        info = video_info(source)
        width, height = fit_dimensions(int(info["width"]), int(info["height"]), 0, args.height)
    except Exception as exc:
        raise Refused("input_unreadable", f"The film cannot be read: {source}") from exc
    if not args.comfy_dir:
        raise Refused("bad_arguments", "Give the folder of ComfyUI with --comfy-dir.")
    comfy_dir = Path(args.comfy_dir).expanduser().resolve()
    if not (comfy_dir / "main.py").is_file():
        raise Refused("comfy_folder", f"There is no ComfyUI in {comfy_dir}.")
    comfy_output = check_comfy(url, comfy_dir, args.comfy_output)

    output = Path(args.output).expanduser().resolve() if args.output else None
    if output and output.exists():
        raise Refused("output_exists", f"The file exists already and stays as it is: {output}")
    if output and output.suffix.lower() != ".mp4":
        raise Refused("bad_arguments", "--output has to end in .mp4")

    folder = new_job()
    if output is None:
        plain = default_output(source, width, height, "seedvr2")
        output = plain.with_name(f"{plain.stem}_job{folder.name}{plain.suffix}")
        while output.exists():  # the job folders were cleared, so the numbers began again
            output = output.with_name(f"{output.stem}_new{output.suffix}")
    write_json(folder / "job.json", {
        "url": url,
        "output": str(output),
        "arguments": [
            "--input", str(source), "--output", str(output), "--method", "seedvr2", "--seedvr2-model", MODEL,
            "--target-width", str(width), "--target-height", str(height),
            "--comfy-url", url, "--comfy-dir", str(comfy_dir), "--comfy-output-root", str(comfy_output),
            "--keep-comfy-loaded",  # never /free
        ],
    })
    detached: dict[str, Any] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    )
    with (folder / "log.txt").open("ab") as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_supervise", str(folder)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=ROOT, close_fds=True, **detached,
        )
    return report(folder)


# --- the background part ---------------------------------------------------------------------------

def supervise(folder: Path) -> int:
    """Run the upscale in a process of its own, watch for cancelling, and always leave a result behind."""
    write_state(folder, "running")
    process = None
    try:
        job = read_json(folder / "job.json")
        own: set[str] = set()
        comfy_guard.install(job["url"], own)
        cancel = folder / "cancel"
        if not cancel.exists():
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "_render", str(folder)],
                stdin=subprocess.PIPE, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                start_new_session=os.name != "nt",
            )
            while process.poll() is None and not cancel.exists():
                write_state(folder, "running")
                time.sleep(1)
            if process.poll() is None:
                terminate_process_tree(process)
                try:
                    process.wait(15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            elif process.returncode == 0:
                write_state(folder, "done")
                return 0
        ending = "cancelling" if cancel.exists() else "running"
        prompts, clients = sent_prompts(folder)
        own.update(prompts)
        left = comfy_guard.cancel_own(job["url"], own, clients, beat=lambda: write_state(folder, ending))
        if cancel.exists():
            write_state(folder, "cancelled", left)
        else:
            write_state(folder, "failed", " ".join(filter(None, [last_error(folder), left])))
        return 0
    except Exception as exc:
        if process and process.poll() is None:
            terminate_process_tree(process)
        write_state(folder, "failed", f"{type(exc).__name__}: {exc}")
        raise


def last_error(folder: Path) -> str:
    lines = (folder / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    return next((line.strip()[:600] for line in reversed(lines) if line.strip()), "The upscale failed.")


def render(folder: Path) -> int:
    """The upscale itself, behind the guard. Ends with its supervisor, whose end closes our stdin."""
    lifeline = os.dup(0)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)

    def end_with_supervisor() -> None:
        os.read(lifeline, 1)
        os._exit(1)

    threading.Thread(target=end_with_supervisor, daemon=True).start()
    job = read_json(folder / "job.json")
    comfy_guard.install(job["url"])

    import comfy_api
    import upscale_video

    def note_prompt(prompt_id: str, client_id: str) -> None:
        with (folder / "prompts.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"{prompt_id} {client_id}\n")
        if (folder / "cancel").exists():
            raise SystemExit("Cancelled.")

    comfy_api.on_prompt = note_prompt
    return upscale_video.run(upscale_video.build_parser().parse_args(job["arguments"]))


# --- cancel ----------------------------------------------------------------------------------------

def cancel_job(folder: Path, wait: float = 20.0) -> dict[str, Any]:
    state = current_state(folder)
    if state["state"] in FINISHED and not state.get("dead"):
        return report(folder)
    (folder / "cancel").touch()
    if state.get("dead"):  # nobody is left to do it, so take what it had sent out of ComfyUI here
        prompts, clients = sent_prompts(folder)
        left = ""
        if prompts:
            url = read_json(folder / "job.json")["url"]
            comfy_guard.install(url, prompts)
            left = comfy_guard.cancel_own(url, prompts, clients, wait=wait)
        write_state(folder, "cancelled", left)
        return report(folder)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline and current_state(folder)["state"] not in FINISHED:
        time.sleep(0.5)
    result = report(folder)
    if result["state"] not in FINISHED:
        result.update(state="cancelling", message="ComfyUI is still finishing the current section. Ask for the status again later.")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = Parser(description="Upscale a film with SeedVR2 in ComfyUI: start, status, cancel. Prints one JSON object.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
    begin = commands.add_parser("start", allow_abbrev=False, help="Start a job and return at once.")
    begin.add_argument("--input", required=True, help="The film.")
    begin.add_argument("--comfy-url", required=True, help="The ComfyUI to use, for example http://127.0.0.1:8189. Port 8188 is refused.")
    begin.add_argument("--comfy-dir", default=load_local_config().get("comfy_dir", ""), help="Folder of that ComfyUI. Default: the one in the settings of ARP.")
    begin.add_argument("--comfy-output", default="", help="Its output folder. Default: the one it was started with.")
    begin.add_argument("--height", type=int, choices=[720, 1080, 1440, 2160], default=1080, help="Height of the finished film; the width follows.")
    begin.add_argument("--output", default="", help="The finished film (.mp4). An existing file is never replaced.")
    status = commands.add_parser("status", help="How far a job is. Asks only the job's files, never ComfyUI.")
    status.add_argument("job", nargs="?", help="Number of the job. Default: the newest.")
    stop = commands.add_parser("cancel", help="Cancel a job and only its own work in ComfyUI.")
    stop.add_argument("job", help="Number of the job.")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] in {"_supervise", "_render"}:
        return (supervise if argv[0] == "_supervise" else render)(Path(argv[1]))
    try:
        args = build_parser().parse_args(argv)
        if args.command == "start":
            result = start(args)
        elif args.command == "status":
            result = report(job_folder(args.job))
        else:
            result = cancel_job(job_folder(args.job))
        answer, code = {"ok": True, **result}, 0
    except Refused as exc:
        answer, code = {"ok": False, "error": exc.code, "message": str(exc)}, 2
    except Exception as exc:
        answer, code = {"ok": False, "error": "internal", "message": f"{type(exc).__name__}: {exc}"}, 2
    print(json.dumps(answer), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
