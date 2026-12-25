"""scripts/upscale_job.py against a stand-in for ComfyUI, with real processes and real films."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "upscale_job.py"
sys.path.insert(0, str(ROOT / "scripts"))

import comfy_guard  # noqa: E402
from common import find_ffmpeg, video_info  # noqa: E402

FOREIGN = [0, "somebody-else", {}, {"client_id": "somebody-else"}, []]


class FakeComfy:
    """Keeps every request. Runs a prompt by scaling its film, or never finishes it when ``hang`` is set."""

    def __init__(self, folder: Path, port: int = 0, results: str = "elsewhere") -> None:
        self.folder, self.requests, self.history = folder, [], {}
        self.results = folder / results
        self.delay = 0.0
        self.when_queued = lambda: None
        self.running: list = []
        self.pending: list = []
        self.version, self.hang, self.as_pending, self.fail = "0.3.57", False, False, False
        self.argv: list[str] | None = None
        self.honours_id = True
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                pass

            def answer(self, value: object, status: int = 200) -> None:
                body = b"" if value is None else json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                fake.requests.append(("GET", self.path, None))
                if self.path == "/system_stats":
                    argv = fake.argv if fake.argv is not None else ["main.py", "--port", str(fake.port)]
                    self.answer({"system": {"comfyui_version": fake.version, "argv": argv}, "devices": []})
                elif self.path == "/queue":
                    self.answer({"queue_running": fake.running, "queue_pending": fake.pending})
                elif self.path == "/object_info":
                    self.answer({
                        "VHS_LoadVideo": {}, "VHS_VideoCombine": {}, "SeedVR2LoadDiTModel": {}, "SeedVR2VideoUpscaler": {},
                        "SeedVR2LoadVAEModel": {"input": {"required": {"model": [["ema_vae_fp16.safetensors"], {}]}}},
                    })
                elif self.path.startswith("/history/"):
                    key = self.path.rsplit("/", 1)[1]
                    self.answer({key: fake.history[key]} if key in fake.history else {})
                else:
                    self.answer({}, 404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"null")
                fake.requests.append(("POST", self.path, body))
                if self.path == "/prompt":
                    prompt_id = body["prompt_id"] if fake.honours_id else f"server-{len(fake.requests)}"
                    fake.when_queued()
                    time.sleep(fake.delay)
                    entry = [1, prompt_id, body["prompt"], {"client_id": body["client_id"]}, []]
                    if fake.hang:
                        (fake.pending if fake.as_pending else fake.running).append(entry)
                    else:
                        fake.render(prompt_id, body["prompt"])
                    self.answer({"prompt_id": prompt_id, "number": 1})
                elif self.path == "/queue":
                    fake.pending = [entry for entry in fake.pending if entry[1] not in body["delete"]]
                    self.answer(None)
                elif self.path == "/interrupt":
                    fake.running = [entry for entry in fake.running if entry[1] != body.get("prompt_id")]
                    self.answer(None)
                else:
                    self.answer({}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def render(self, prompt_id: str, prompt: dict) -> None:
        if self.fail:
            self.history[prompt_id] = {"status": {"status_str": "error", "messages": [["execution_error", {"exception_message": "out of memory"}]]}}
            return
        target = self.results / "result.mp4"
        subprocess.run([
            find_ffmpeg(), "-y", "-v", "error", "-i", str(self.folder / "input" / prompt["1"]["inputs"]["video"]),
            "-vf", f"scale=-2:{prompt['4']['inputs']['resolution']}", "-c:v", "libx264", str(target),
        ], check=True)
        self.history[prompt_id] = {"status": {"completed": True}, "outputs": {"5": {"gifs": [{"filename": "result.mp4", "subfolder": "", "type": "output"}]}}}

    def posts(self) -> list[tuple[str, object]]:
        return [(path, body) for method, path, body in self.requests if method == "POST"]


@pytest.fixture
def protected():
    """Listens on 8188 and counts who calls. Where a real ComfyUI is there, it is left alone."""
    listener = socket.socket()
    if os.name != "nt":
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", 8188))
    except OSError:
        listener.close()
        pytest.skip("port 8188 is in use on this computer")
    listener.listen()
    listener.settimeout(0.1)  # a blocked accept would keep the port open after close()
    over = threading.Event()
    calls: list[object] = []

    def count() -> None:
        while not over.is_set():
            try:
                connection, address = listener.accept()
            except TimeoutError:
                continue
            calls.append(address)
            connection.close()

    counter = threading.Thread(target=count, daemon=True)
    counter.start()
    yield calls
    over.set()
    counter.join()
    listener.close()


@pytest.fixture
def bench(tmp_path: Path):
    comfy_dir = tmp_path / "comfy"
    for name in ("input", "output", "elsewhere", "models/SEEDVR2"):
        (comfy_dir / name).mkdir(parents=True)
    (comfy_dir / "main.py").touch()
    for name in ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors"):
        (comfy_dir / "models" / "SEEDVR2" / name).touch()
    film = tmp_path / "film.mp4"
    subprocess.run([find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=24", "-frames:v", "10", "-c:v", "libx264", str(film)], check=True)
    comfy = FakeComfy(comfy_dir)
    comfy.argv = ["main.py", "--port", str(comfy.port), "--output-directory", str(comfy.results)]
    env = {**os.environ, "ARP_UPSCALE_JOBS": str(tmp_path / "jobs"), "HTTP_PROXY": "http://127.0.0.1:8188", "http_proxy": "http://127.0.0.1:8188"}

    class Bench:
        pass

    result = Bench()
    result.comfy, result.film, result.dir, result.jobs = comfy, film, comfy_dir, tmp_path / "jobs"
    result.output = tmp_path / "film_upscaled_job_test.mp4"

    def call(*arguments: str) -> dict:
        run = subprocess.run([sys.executable, str(SCRIPT), *arguments], capture_output=True, text=True, env=env, timeout=120)
        assert len(run.stdout.strip().splitlines()) == 1, run.stdout + run.stderr
        answer = json.loads(run.stdout)
        assert run.returncode == (0 if answer["ok"] else 2)
        return answer

    def begin(*more: str, url: str = "") -> dict:
        return call("start", "--input", str(film), "--comfy-url", url or comfy.url, "--comfy-dir", str(comfy_dir), "--height", "720", "--output", str(result.output), *more)

    def until(condition, seconds: float = 90) -> None:
        end = time.monotonic() + seconds
        while not condition():
            log = result.jobs / "1" / "log.txt"
            assert time.monotonic() < end, log.read_text() if log.exists() else "no log"
            time.sleep(0.2)

    def long_film(seconds: int) -> None:
        subprocess.run([find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=160x120:r=8:d={seconds}", "-c:v", "libx264", str(film)], check=True)

    result.long_film = long_film
    result.call, result.begin, result.until = call, begin, until
    yield result
    comfy.server.shutdown()
    comfy.server.server_close()
    for left in (ROOT / ".cache" / "upscale_ai").glob("film_upscaled_job_test*"):
        left.unlink()


def test_a_job_runs_to_the_end_and_asks_only_the_given_address(bench, protected) -> None:
    started = bench.begin()
    assert started["ok"] and started["job"] == 1 and started["state"] in {"starting", "running"}
    bench.until(lambda: bench.call("status", "1")["state"] in {"done", "failed"})
    status = bench.call("status")
    assert (status["state"], status["percent"]) == ("done", 100), (bench.jobs / "1" / "log.txt").read_text()
    assert (video_info(bench.output)["width"], video_info(bench.output)["height"]) == (960, 720)

    (path, body), = bench.comfy.posts()  # one prompt: no /free, no /interrupt
    assert path == "/prompt"
    assert body["prompt"]["2"]["inputs"]["model"] == "seedvr2_ema_3b_fp16.safetensors"
    assert protected == []
    node = body["prompt"]["4"]["inputs"]
    assert (node["batch_size"], node["temporal_overlap"]) == (5, 0)
    assert bench.begin()["error"] == "output_exists"


def test_the_batches_of_seedvr2_can_be_chosen(bench) -> None:
    bench.long_film(3)  # 24 frames: 13 + 10 are one section, and the last frame needs another
    assert bench.begin("--batch-size", "5", "--batch-overlap", "5")["error"] == "bad_arguments"
    bench.begin("--batch-size", "13", "--batch-overlap", "3")
    finish(bench)
    nodes = [body["prompt"]["4"]["inputs"] for _path, body in bench.comfy.posts()]
    assert [(node["batch_size"], node["temporal_overlap"]) for node in nodes] == [(13, 3)] * 2
    assert video_info(bench.output)["frames"] == 24


def test_the_measurement_finds_a_double_exposure_and_a_step() -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "benchmarks" / "messwerkzeuge"))
    import gruppen

    film = np.full((12, 360, 480), 40, np.float32)
    for index in range(12):
        film[index, 100:200, 30 * (index // 2) + 20:][:, :60] = 200  # every picture is shown twice
    assert gruppen.measure(film, film)["geist"] == 0 and gruppen.measure(film, film)["sprung"] == 0
    result = film.copy()
    result[6] = 0.7 * film[6] + 0.3 * film[5]
    result[9] += 6
    found = gruppen.measure(film, result)
    assert (found["geist"], found["geist_bild"]) == (0.3, 6)
    assert found["wiederholt"] == 6 and found["sprung_max"] > 4


@pytest.mark.parametrize("url", ["http://127.0.0.1:8188", "http://localhost:8188/", "http://127.0.0.1:08188", "http://[::1]:8188"])
def test_the_protected_port_is_refused_without_a_single_connection(bench, protected, url: str) -> None:
    assert bench.begin(url=url)["error"] == "protected_port"
    assert protected == [] and not bench.jobs.exists()


def test_the_address_is_never_guessed(bench, protected) -> None:
    assert bench.call("start", "--input", str(bench.film))["error"] == "bad_arguments"
    for url in ("http://127.0.0.1", "127.0.0.1:8189", "https://127.0.0.1:8189", "http://127.0.0.1:x"):
        assert bench.begin(url=url)["error"] == "bad_address"
    assert protected == []


def test_a_tunnel_to_the_protected_comfy_is_noticed(bench) -> None:
    for bench.comfy.argv in (["main.py"], ["main.py", "--port=8188"]):
        assert bench.begin()["error"] == "protected_port"
    assert bench.comfy.posts() == []


def test_start_refuses_what_would_fail_later(bench) -> None:
    bench.comfy.running = [FOREIGN]
    assert bench.begin()["error"] == "comfy_busy"
    bench.comfy.running = []
    (bench.dir / "models" / "SEEDVR2" / "ema_vae_fp16.safetensors").unlink()
    refused = bench.begin()
    assert refused["error"] == "model_missing" and "ema_vae_fp16" in refused["message"]
    bench.comfy.server.shutdown()
    bench.comfy.server.server_close()
    assert bench.begin()["error"] == "comfy_unreachable"
    assert bench.comfy.posts() == [] and not bench.jobs.exists()
    assert bench.call("status")["error"] == "unknown_job"
    assert bench.call("cancel", "7")["error"] == "unknown_job"


@pytest.mark.parametrize("honours_id", [True, False])
def test_cancel_stops_only_its_own_running_prompt(bench, protected, honours_id: bool) -> None:
    bench.comfy.hang, bench.comfy.honours_id = True, honours_id
    bench.begin()
    bench.until(lambda: bench.comfy.running)
    own = bench.comfy.running[0][1]
    bench.comfy.pending = [FOREIGN]
    assert bench.begin("--height", "1080")["error"] == "comfy_busy"
    assert bench.call("cancel", "1")["state"] == "cancelled"
    assert bench.comfy.posts()[1:] == [("/interrupt", {"prompt_id": own})]
    assert bench.comfy.pending == [FOREIGN] and protected == []
    assert bench.call("cancel", "1")["state"] == "cancelled"


def test_cancel_takes_a_waiting_prompt_out_and_leaves_the_running_one(bench) -> None:
    bench.comfy.hang = bench.comfy.as_pending = True
    bench.begin()
    bench.until(lambda: bench.comfy.pending)
    own = bench.comfy.pending[0][1]
    bench.comfy.running = [FOREIGN]
    assert bench.call("cancel", "1")["state"] == "cancelled"
    assert bench.comfy.posts()[1:] == [("/queue", {"delete": [own]})]
    assert bench.comfy.running == [FOREIGN]


def test_an_old_comfy_is_never_interrupted(bench) -> None:
    bench.comfy.hang, bench.comfy.version = True, "0.3.56"
    bench.begin()
    bench.until(lambda: bench.comfy.running)
    assert bench.call("cancel", "1")["state"] == "cancelling"
    bench.comfy.running = []  # it finished the section by itself
    bench.until(lambda: bench.call("status", "1")["state"] == "cancelled")
    assert [path for path, _body in bench.comfy.posts()] == ["/prompt"]


def test_a_failure_in_comfy_is_reported(bench) -> None:
    bench.comfy.fail = True
    bench.begin()
    bench.until(lambda: bench.call("status", "1")["state"] == "failed")
    assert "out of memory" in bench.call("status", "1")["message"]


def test_the_guard_refuses_everything_that_could_touch_others() -> None:
    """In a process of its own, because an audit hook stays."""
    code = """
import json, socket, sys, urllib.request
sys.path.insert(0, sys.argv[1])
import comfy_guard, comfy_api
url = "http://127.0.0.1:59998"
comfy_guard.install([url], {"mine"})
refused = 0
def attempt(call):
    global refused
    try: call()
    except comfy_guard.GuardError: refused += 1
post = lambda path, body: lambda: comfy_guard.request(url, path, body)
for call in (post("/free", {}), post("/interrupt", {}), post("/interrupt", {"prompt_id": "other"}), post("/queue", {"clear": True}),
             post("/queue", {"delete": ["mine", "other"]}), post("/queue", {"delete": []}),
             lambda: urllib.request.urlopen("http://127.0.0.1:59997/queue"),
             lambda: socket.create_connection(("127.0.0.1", 8188)), lambda: socket.create_connection(("127.0.0.1", 59997))):
    attempt(call)
assert comfy_api.free_comfy_models(url) is False and comfy_api.interrupt_comfy(url) is False
print(refused)
"""
    run = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], capture_output=True, text=True, timeout=60)
    assert run.stdout.strip().endswith("9"), run.stdout + run.stderr


def test_a_redirect_is_not_followed(bench, protected) -> None:
    class Redirect(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:8188" + self.path)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert bench.begin(url=f"http://127.0.0.1:{server.server_address[1]}")["error"] == "comfy_unreachable"
    finally:
        server.shutdown()
        server.server_close()
    assert protected == []


def test_cancelling_a_job_whose_process_is_gone_still_clears_its_prompt(bench) -> None:
    folder = bench.jobs / "3"
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({"url": bench.comfy.url, "output": ""}))
    (folder / "state.json").write_text(json.dumps({"state": "running", "message": "", "updated": time.time() - 3600}))
    (folder / "prompts.txt").write_text("mine client\n")
    assert bench.call("status", "3")["state"] == "failed"
    bench.comfy.running, bench.comfy.pending = [FOREIGN], [[2, "mine", {}, {}, []]]
    assert bench.call("cancel", "3")["state"] == "cancelled"
    assert bench.comfy.posts() == [("/queue", {"delete": ["mine"]})]


def test_only_checked_addresses_get_through() -> None:
    assert comfy_guard.checked_url("http://127.0.0.1:8189/") == "http://127.0.0.1:8189"
    with pytest.raises(ValueError):
        comfy_guard.checked_url("http://user@127.0.0.1:8189")


@pytest.fixture
def guest(bench):
    """A second ComfyUI of the same installation, on the protected port."""
    (bench.dir / "film").mkdir()
    if os.name == "nt":  # there a second server could share the port unnoticed
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 8188)) == 0:
                pytest.skip("port 8188 is in use on this computer")
    try:
        second = FakeComfy(bench.dir, 8188, "film")
    except OSError:
        pytest.skip("port 8188 is in use on this computer")
    second.argv = ["main.py", "--output-directory", str(second.results)]
    yield second
    second.server.shutdown()
    second.server.server_close()


BOTH = ("--comfy-url", "http://127.0.0.1:8188")


def sections(comfy: FakeComfy) -> list[str]:
    return [body["prompt"]["1"]["inputs"]["video"] for path, body in comfy.posts() if path == "/prompt"]


def finish(bench) -> None:
    bench.until(lambda: bench.call("status", "1")["state"] in {"done", "failed"})
    assert bench.call("status", "1")["state"] == "done", (bench.jobs / "1" / "log.txt").read_text()


def picture(film: Path, second: float):
    import numpy as np

    raw = subprocess.run([find_ffmpeg(), "-v", "error", "-ss", str(second), "-i", str(film), "-frames:v", "1", "-vf", "scale=80:60", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).astype(int)


def test_two_comfy_share_the_sections_and_the_film_stays_in_order(bench, guest) -> None:
    bench.long_film(20)
    bench.comfy.delay = guest.delay = 1.0
    assert bench.begin(*BOTH)["ok"]
    finish(bench)
    here, there = sections(bench.comfy), sections(guest)
    assert here and there and len(here + there) == len(set(here + there)) == 4
    assert {path for path, _body in bench.comfy.posts() + guest.posts()} == {"/prompt"}
    assert video_info(bench.output)["frames"] == 160
    for second in (1, 8, 14, 19):
        assert abs(picture(bench.output, second) - picture(bench.film, second)).mean() < 8


def test_the_same_address_twice_is_refused(bench) -> None:
    assert bench.begin("--comfy-url", bench.comfy.url)["error"] == "bad_address"
    assert bench.comfy.requests == []


@pytest.mark.parametrize("busy_first", [False, True])
def test_a_busy_comfy_is_named_and_left_out(bench, guest, busy_first: bool) -> None:
    busy, free = (bench.comfy, guest) if busy_first else (guest, bench.comfy)
    busy.running = [FOREIGN]
    free.delay = 2.0
    started = bench.begin(*BOTH)
    assert started["busy"] == [busy.url] and started["comfy"] == [free.url]
    assert started["message"] == f"{busy.url} is busy with other work. The job runs on {free.url} alone."
    finish(bench)
    assert busy.posts() == [] and len(sections(free)) == 1


@pytest.mark.parametrize("leave_protected", [True, False])
def test_one_of_the_two_can_be_left_out(bench, guest, leave_protected: bool) -> None:
    out, used = (guest, bench.comfy) if leave_protected else (bench.comfy, guest)
    assert bench.begin(*BOTH, "--without", str(out.port))["comfy"] == [used.url]
    finish(bench)
    assert out.requests == [] and len(sections(used)) == 1


def test_without_has_to_name_one_of_two(bench) -> None:
    assert bench.begin("--without", str(bench.comfy.port))["error"] == "bad_arguments"
    assert bench.begin(*BOTH, "--without", "1")["error"] == "bad_arguments"
    assert bench.comfy.requests == []


def test_with_both_busy_nothing_starts(bench, guest) -> None:
    bench.comfy.running, guest.pending = [FOREIGN], [FOREIGN]
    refused = bench.begin(*BOTH)
    assert refused["error"] == "comfy_busy" and guest.url in refused["message"] and bench.comfy.url in refused["message"]
    assert bench.comfy.posts() == guest.posts() == [] and not bench.jobs.exists()


def test_the_only_comfy_is_waited_for_while_it_has_other_work(bench) -> None:
    bench.long_film(13)
    bench.comfy.when_queued = lambda: setattr(bench.comfy, "pending", [FOREIGN])
    bench.begin()
    bench.until(lambda: bench.call("status", "1")["busy"] == [bench.comfy.url])
    assert "waits" in bench.call("status", "1")["message"] and len(sections(bench.comfy)) == 1
    bench.comfy.when_queued, bench.comfy.pending = (lambda: None), []
    finish(bench)
    assert len(sections(bench.comfy)) == 3


def test_the_addresses_can_come_from_the_settings(tmp_path: Path, monkeypatch) -> None:
    import upscale_job

    def named(urls: str) -> str:
        monkeypatch.setattr(upscale_job, "load_local_config", lambda: {"comfy_url": "http://127.0.0.1:8189", "upscale_comfy_urls": urls})
        seen: list[list[str]] = []
        monkeypatch.setattr(comfy_guard, "install", lambda urls, **_more: seen.append(urls))
        with pytest.raises(upscale_job.Refused) as refused:
            upscale_job.start(upscale_job.build_parser().parse_args(["start", "--input", str(tmp_path / "none.mp4")]))
        return seen[0] if seen else refused.value.code

    assert named("http://127.0.0.1:8189 http://127.0.0.1:8188") == ["http://127.0.0.1:8189", "http://127.0.0.1:8188"]
    assert named("http://127.0.0.1:8188") == "protected_port"
    assert named("") == "bad_arguments"  # comfy_url, the setting of the page, is not used


def test_a_guest_that_gets_other_work_gets_no_further_section(bench, guest) -> None:
    bench.long_film(26)
    bench.comfy.delay = 3.0

    def other_work() -> None:  # comes in while our first section is being worked on
        guest.pending = [FOREIGN]

    guest.when_queued = other_work
    bench.begin(*BOTH)
    bench.until(lambda: bench.call("status", "1")["busy"] == [guest.url])
    finish(bench)
    assert len(sections(guest)) == 1 and len(sections(bench.comfy)) == 4
    assert guest.pending == [FOREIGN] and [path for path, _body in guest.posts()] == ["/prompt"]
    assert video_info(bench.output)["frames"] == 208


def test_a_section_that_ended_up_behind_other_work_is_taken_back(bench, guest) -> None:
    bench.long_film(13)
    bench.comfy.delay, guest.hang, guest.as_pending = 1.0, True, True

    def other_work() -> None:
        guest.running = [FOREIGN]

    guest.when_queued = other_work
    bench.begin(*BOTH)
    finish(bench)
    assert guest.running == [FOREIGN] and guest.pending == []
    assert {path for path, _body in guest.posts()} == {"/prompt", "/queue"}
    assert video_info(bench.output)["frames"] == 104


def test_an_error_on_the_guest_does_not_end_the_job(bench, guest) -> None:
    bench.long_film(13)
    guest.fail = True
    bench.comfy.delay = 1.0
    bench.begin(*BOTH)
    finish(bench)
    assert len(sections(guest)) == 1
    assert "out of memory" in (bench.jobs / "1" / "log.txt").read_text()


def test_cancel_takes_only_its_own_work_out_of_both(bench, guest) -> None:
    bench.long_film(13)
    bench.comfy.hang = guest.hang = True
    bench.begin(*BOTH)
    bench.until(lambda: bench.comfy.running and guest.running)
    own = [comfy.running[0][1] for comfy in (bench.comfy, guest)]
    guest.pending = [FOREIGN]
    assert bench.call("cancel", "1")["state"] == "cancelled"
    assert [comfy.posts()[1:] for comfy in (bench.comfy, guest)] == [[("/interrupt", {"prompt_id": prompt})] for prompt in own]
    assert guest.pending == [FOREIGN]
