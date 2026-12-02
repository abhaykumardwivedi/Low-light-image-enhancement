"""Speed measurement helpers (PID Section 9.7, experiment E5).

A single stopwatch reading is noisy: the first call is often slow (memory is allocated, caches are
cold, a GPU starts up), and other programs on the computer can interrupt any one call. So we
first run the function a few times without measuring ("warm-up"), then time it many times and
report the MEDIAN, which ignores a few unusually slow runs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Timing:
    """Times of one function, in milliseconds."""

    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    runs: int


def time_call(
    fn: Callable[[], Any],
    warmup: int = 5,
    runs: int = 20,
    sync: Callable[[], None] | None = None,
) -> Timing:
    """Time `fn()` after `warmup` untimed calls; return median, mean, min and max over `runs`.

    Args:
        fn: function with no arguments (wrap your call in a lambda).
        sync: optional function called before reading the clock, e.g. torch.cuda.synchronize, so
            that GPU work that runs in the background is finished before we stop the stopwatch.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()  # perf_counter: the most precise clock Python offers
        fn()
        if sync is not None:
            sync()
        times.append(1000 * (time.perf_counter() - t0))
    arr = np.asarray(times)
    return Timing(
        float(np.median(arr)), float(arr.mean()), float(arr.min()), float(arr.max()), runs
    )


def cuda_sync_or_none() -> Callable[[], None] | None:
    """torch.cuda.synchronize if a GPU is in use, else None (also None when torch is missing)."""
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.synchronize if torch.cuda.is_available() else None
