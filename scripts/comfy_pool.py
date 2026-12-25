"""Share the sections of one film between the main ComfyUI and guests on other graphics cards."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any, Callable


def share(count: int, main: Any, guests: list[Any], work: Callable[[int, Any], None], left: Callable[[Any, BaseException], None]) -> None:
    """Call work(index, place) once for every index, on ``main`` and on each guest at the same time.

    A guest is a place that may be needed for something else at any moment. Whatever goes wrong there
    ends its part: its section goes back to the others and ``left`` is told. An error on ``main`` is raised.
    """
    waiting = deque(range(count))
    finished = 0
    change = threading.Condition()

    def take() -> int | None:
        """The next section. Waits while a guest still works on one that it may give back."""
        with change:
            while not waiting and finished < count:
                change.wait()
            return waiting.popleft() if waiting else None

    def done() -> None:
        nonlocal finished
        with change:
            finished += 1
            change.notify_all()

    def guest(place: Any) -> None:
        while (index := take()) is not None:
            try:
                work(index, place)
            except BaseException as exc:
                try:
                    left(place, exc)
                finally:
                    with change:
                        waiting.appendleft(index)
                        change.notify_all()
                return
            done()

    for place in guests:
        # Daemons, so that an error on the main place ends the program at once.
        threading.Thread(target=guest, args=(place,), daemon=True).start()
    while (index := take()) is not None:
        work(index, main)
        done()
