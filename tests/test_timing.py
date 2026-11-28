import pytest

from lowlight.timing import time_call


def test_time_call_runs_warmup_plus_timed_runs():
    calls = []
    t = time_call(lambda: calls.append(1), warmup=3, runs=7)
    assert len(calls) == 10
    assert t.runs == 7
    assert 0 <= t.min_ms <= t.median_ms <= t.max_ms


def test_time_call_uses_sync():
    synced = []
    time_call(lambda: None, warmup=0, runs=2, sync=lambda: synced.append(1))
    assert len(synced) == 3  # once after warm-up, once per timed run


def test_time_call_needs_a_run():
    with pytest.raises(ValueError):
        time_call(lambda: None, runs=0)
