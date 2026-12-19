"""Long native calls give the Python interpreter back while they run.

A caller can then measure several channels or fields from a thread pool, and
other Python threads (a progress bar, a web server) keep running. The check is
direct: a thread runs the call while the main thread spins in a Python loop and
records its longest pause. If the native code held the GIL for the whole call,
the main thread could not run until the call returned, and its longest pause
would be about as long as the call.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np
import pytest

import cp_anywhere as cp
from cp_anywhere import _native, quality

SIZE = 1500
CHANNELS = ("DNA", "ER", "Mito", "AGP", "RNA")
# A free interpreter pauses a spinning loop for milliseconds. Holding the GIL
# for the call would make the pause about as long as the call itself.
MAX_PAUSE_SHARE = 0.3
MIN_CALL_SECONDS = 0.1


def _field() -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(0)
    images = {
        name: rng.integers(0, 60000, (SIZE, SIZE), dtype=np.uint16) for name in CHANNELS
    }
    labels = np.zeros((SIZE, SIZE), dtype=np.uint32)
    for index, row in enumerate(range(20, SIZE - 40, 80), start=1):
        labels[row : row + 40, row : row + 40] = index
    return images, labels


def _longest_pause_while_running(call: Callable[[], object]) -> tuple[float, float]:
    """Run ``call`` in a thread; return the main thread's longest loop pause and the call's time."""
    finished = threading.Event()
    seconds: list[float] = []
    errors: list[BaseException] = []

    def run() -> None:
        start = time.perf_counter()
        try:
            call()
        except BaseException as error:  # noqa: BLE001 - reported on the main thread
            errors.append(error)
        finally:
            seconds.append(time.perf_counter() - start)
            finished.set()

    worker = threading.Thread(target=run)
    worker.start()
    longest = 0.0
    last = time.perf_counter()
    while not finished.is_set():
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    worker.join()
    if errors:
        raise errors[0]
    return longest, seconds[0]


def _quality() -> object:
    images, _ = _field()
    profile = quality.QcProfile.from_criteria(
        name="gil",
        version="1",
        criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
    )
    return lambda: quality.assess_image(images, profile, image_id="gil")


def _granularity() -> object:
    images, labels = _field()
    plane = images["DNA"].astype(np.float64) / 65535
    return lambda: cp.measure_granularity(
        plane, objects={"Cells": labels}, subsample_size=0.5, image_sample_size=0.5
    )


def _colocalization() -> object:
    images, labels = _field()
    planes = {name: image.astype(np.float64) / 65535 for name, image in images.items()}
    return lambda: cp.measure_colocalization(
        planes, objects=labels, wants_object_measurements=True, do_costes=False
    )


def _image_quality() -> object:
    images, _ = _field()
    plane = images["DNA"].astype(np.float64) / 65535
    return lambda: _native.measure_image_quality(
        plane, "DNA", [3, 5], True, False, None, False, intensity=True
    )


@pytest.mark.parametrize(
    "make_call",
    [_quality, _granularity, _colocalization, _image_quality],
    ids=[
        "assess_image",
        "measure_granularity",
        "measure_colocalization",
        "measure_image_quality",
    ],
)
def test_a_long_native_call_lets_other_python_threads_run(
    make_call: Callable[[], Callable[[], object]],
) -> None:
    call = make_call()
    longest, seconds = _longest_pause_while_running(call)
    assert seconds > MIN_CALL_SECONDS, (
        "the call is too short to tell whether it held the GIL"
    )
    assert longest < MAX_PAUSE_SHARE * seconds, (
        f"the main thread was paused for {longest:.2f}s during a {seconds:.2f}s call"
    )
