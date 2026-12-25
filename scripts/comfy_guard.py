"""Keep a process to the ComfyUI it was given, and to its own prompts there.

For a computer where a second ComfyUI does somebody else's work. The guard sits below the code that
talks to ComfyUI, so that code cannot get around it by mistake: any other address, a redirect, a proxy
and every request that could touch work of others (a general /interrupt, /free, clearing the queue) fails.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

# ComfyUI's standard port, where the ComfyUI that must be left alone runs.
PROTECTED_PORT = 8188
# The first ComfyUI whose /interrupt looks at prompt_id. Older ones stop whatever is running.
TARGETED_INTERRUPT = (0, 3, 57)


class GuardError(OSError):
    """A request that the guard refused. An OSError, so that callers treat it like a failed connection."""


def checked_url(text: str, released: bool = False) -> str:
    """The address as http://host:port, or a ValueError that says what is wrong with it.

    ``released`` lets the protected port through, for a job that was given it on purpose.
    """
    try:
        parts = urlsplit(text.strip())
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"Not a valid ComfyUI address: {text}") from exc
    if parts.scheme != "http" or not parts.hostname or parts.username is not None or parts.path not in {"", "/"} or parts.query or parts.fragment:
        raise ValueError(f"Not a valid ComfyUI address: {text}. Write it like http://127.0.0.1:8189")
    if port is None:
        raise ValueError(f"The ComfyUI address has no port: {text}. Write it like http://127.0.0.1:8189")
    if port == PROTECTED_PORT and not released:
        raise ValueError(f"Port {PROTECTED_PORT} is protected. Nothing was sent to it. Use the ComfyUI on another port.")
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"http://{host}:{port}"


class _Guard(urllib.request.BaseHandler):
    handler_order = 100  # before the handlers that open a connection

    def __init__(self, urls: list[str], own: set[str]) -> None:
        self.urls, self.own = urls, own

    def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
        url = next((url for url in self.urls if request.full_url.startswith(url + "/")), None)
        if url is None:
            raise GuardError(f"Refused a request to another address than {', '.join(self.urls)}")
        path = request.full_url[len(url):]
        if request.get_method() == "GET" or path == "/prompt":
            return request
        try:
            body = json.loads(request.data or b"")
        except ValueError:
            body = None
        if path == "/interrupt" and isinstance(body, dict) and set(body) == {"prompt_id"} and body["prompt_id"] in self.own:
            return request
        if path == "/queue" and isinstance(body, dict) and set(body) == {"delete"} and body["delete"] and set(body["delete"]) <= self.own:
            return request
        raise GuardError(f"Refused {request.get_method()} {path}: it could touch the work of others")

    https_request = http_request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def install(urls: list[str], own: set[str] | None = None, released: bool = False) -> None:
    """Guard this process for the rest of its life. ``own`` holds the ids of prompts it may cancel."""
    urls = [checked_url(url, released) for url in urls]
    allowed = set()
    for url in urls:
        parts = urlsplit(url)
        host, port = parts.hostname or "", parts.port
        allowed |= {(info[4][0], port) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)} | {(host, port)}
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"

    def audit(event: str, args: tuple[Any, ...]) -> None:
        # Below every HTTP and websocket library. An audit hook cannot be taken off again.
        if event == "socket.connect" and isinstance(args[1], tuple) and tuple(args[1][:2]) not in allowed:
            raise GuardError(f"Refused a connection to {args[1][0]}:{args[1][1]}; only {', '.join(urls)} is allowed")

    sys.addaudithook(audit)
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect(), _Guard(urls, own if own is not None else set()))
    )


def request(url: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 10.0) -> Any:
    """One request through the guard. Answers without a body give None."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    call = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=timeout) as response:
        body = response.read()
    return json.loads(body) if body.strip() else None


def version_of(stats: dict[str, Any]) -> tuple[int, ...]:
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", str((stats.get("system") or {}).get("comfyui_version") or ""))
    return tuple(map(int, found.groups())) if found else (0, 0, 0)


def busy_with_others(url: str, own: set[str]) -> bool:
    """Whether that ComfyUI has anything to do that is not ours."""
    queue = request(url, "/queue")
    return any(str(entry[1]) not in own for key in ("queue_running", "queue_pending") for entry in queue.get(key) or [])


def _own_entries(queue: dict[str, Any], key: str, prompts: set[str], clients: set[str]) -> list[str]:
    """The ids of our prompts in one half of the queue, whose entries are [number, id, prompt, extra_data, ...]."""
    found = []
    for entry in queue.get(key) or []:
        extra = entry[3] if len(entry) > 3 and isinstance(entry[3], dict) else {}
        if str(entry[1]) in prompts or extra.get("client_id") in clients:
            found.append(str(entry[1]))
    return found


def cancel_own(url: str, own: set[str], prompts: set[str], clients: set[str], wait: float = 1800.0) -> str:
    """Take our prompts out of one ComfyUI and wait until they are gone. Returns what is left to say, or ''.

    ``prompts`` and ``clients`` are what was sent there; ``own`` is the set given to install(). A running prompt is stopped only where ComfyUI can stop
    a named one; elsewhere it is left to finish, because stopping it could stop somebody else's.
    """
    deadline = time.monotonic() + wait
    unreachable = clear = 0
    targeted: bool | None = None
    asked = 0.0
    while time.monotonic() < deadline:
        try:
            if targeted is None:
                targeted = version_of(request(url, "/system_stats")) >= TARGETED_INTERRUPT
            queue = request(url, "/queue")
            running = _own_entries(queue, "queue_running", prompts, clients)
            pending = _own_entries(queue, "queue_pending", prompts, clients)
            own.update(running, pending)
            if pending:
                request(url, "/queue", {"delete": pending})
            if targeted and running and time.monotonic() - asked > 10:
                for prompt_id in running:
                    request(url, "/interrupt", {"prompt_id": prompt_id})
                asked = time.monotonic()
            unreachable = 0
            clear = 0 if running or pending else clear + 1
            if clear >= 3:  # a prompt sent in the last moment may turn up late
                return ""
        except (OSError, ValueError, TypeError, AttributeError, IndexError):
            unreachable += 1
            if unreachable >= 5:
                return "ComfyUI does not answer, so it could not be checked whether its last section still runs."
        time.sleep(1)
    return "ComfyUI is still working on the last section of this job."
