"""Unit tests for the locked-state build lock (local_scorer).

Run from the project root ~/TSA:
    python -m pytest tests/test_locked_state_lock.py -v

Background: a full-history replay peaks at ~1.1 GB and takes
~35 s on Cloud Run's 1 vCPU / 2 Gi container (max-instances 1),
so two concurrent state builds -- an ATP /report racing a WTA
/report, or a /report racing the 9-minute keepalive -- exceed
the memory limit and OOM-kill the container. Seen live
2027-01-02 as 503 / 429 on the keepalive and dropped /report
connections. get_locked_state / get_frozen_state /
get_20col_state serialize builds behind _STATE_BUILD_LOCK, so a
concurrent caller waits and re-checks the cache instead of
building in parallel. These tests prove that with slow fake
builders (no database replay needed).
"""

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "paper_trading"))

import local_scorer


class _FakeModule:
    """Stand-in for a locked-arm module, with a slow build_state
    that records how many builds run at once."""

    def __init__(self, real_file, tracker, marker):
        self.__file__ = real_file
        self._tracker = tracker
        self._marker = marker

    def _default_weekly_glob(self, data_dir=None):
        # No files match: the weekly fingerprint is just empty.
        return "/nonexistent-dir-xyz/*.csv"

    def build_state(self, conn, data_dir=None):
        tracker = self._tracker
        with tracker["lock"]:
            tracker["active"] += 1
            tracker["max_active"] = max(tracker["max_active"], tracker["active"])
            tracker["builds"] += 1
        try:
            time.sleep(0.3)
            return self._marker
        finally:
            with tracker["lock"]:
                tracker["active"] -= 1


def _tracker():
    return {"lock": threading.Lock(), "active": 0, "max_active": 0, "builds": 0}


def _install_fakes(monkeypatch, tracker):
    """Point both tours' locked modules at slow fakes."""
    real_atp = local_scorer.twentytwo_col_qualmerge.__file__
    real_wta = local_scorer.wta_twenty_col_qm.__file__
    marker_atp, marker_wta = object(), object()
    monkeypatch.setattr(
        local_scorer, "twentytwo_col_qualmerge",
        _FakeModule(real_atp, tracker, marker_atp))
    monkeypatch.setattr(
        local_scorer, "wta_twenty_col_qm",
        _FakeModule(real_wta, tracker, marker_wta))
    return marker_atp, marker_wta


def _run_two_threads(fn_a, fn_b):
    results = {}

    def run(name, fn):
        results[name] = fn()

    thread_a = threading.Thread(target=run, args=("a", fn_a))
    thread_b = threading.Thread(target=run, args=("b", fn_b))
    thread_a.start()
    thread_b.start()
    thread_a.join()
    thread_b.join()
    return results


def test_concurrent_different_tours_serialize_builds(monkeypatch):
    """An ATP and a WTA build at the same time must not overlap:
    at most one build runs at once, and each caller gets its own
    tour's state."""
    tracker = _tracker()
    marker_atp, marker_wta = _install_fakes(monkeypatch, tracker)
    local_scorer._LOCKED_CACHE.clear()
    try:
        results = _run_two_threads(
            lambda: local_scorer.get_locked_state("atp"),
            lambda: local_scorer.get_locked_state("wta"),
        )
    finally:
        local_scorer._LOCKED_CACHE.clear()
    assert tracker["max_active"] == 1
    assert tracker["builds"] == 2
    assert results["a"] is marker_atp
    assert results["b"] is marker_wta


def test_concurrent_same_tour_builds_once(monkeypatch):
    """Two callers for the same tour at the same time pay for one
    build; the second re-checks the cache and reuses it."""
    tracker = _tracker()
    marker_atp, _ = _install_fakes(monkeypatch, tracker)
    local_scorer._LOCKED_CACHE.clear()
    try:
        results = _run_two_threads(
            lambda: local_scorer.get_locked_state("atp"),
            lambda: local_scorer.get_locked_state("atp"),
        )
    finally:
        local_scorer._LOCKED_CACHE.clear()
    assert tracker["max_active"] == 1
    assert tracker["builds"] == 1
    assert results["a"] is marker_atp
    assert results["b"] is marker_atp
