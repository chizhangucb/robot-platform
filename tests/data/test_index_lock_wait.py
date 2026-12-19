"""C03 round 2 (PR 123): a wait for the index lock with a deadline, that a stop signal ends at once.

The lock is ``flock`` on ``index/.lock``. Another holder is modelled by its own open file on another thread, which
``flock`` treats as another process would be (each open file is its own lock owner)."""

import fcntl
import os
import signal
import threading
import time

import pytest

from rplat import stop_signals
from rplat.data.index import Index, IndexBusy


class Holder:
    """Holds ``root/.lock`` from its own open file until ``release``."""

    def __init__(self, root):
        self.f = open(root / ".lock", "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def release(self):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def test_a_lock_not_free_within_the_wait_is_index_busy(tmp_path):
    idx = Index(tmp_path / "index")
    h = Holder(idx.root)
    try:
        t0 = time.time()
        with pytest.raises(IndexBusy, match=r"the index lock was not free within 0\.2 s"):
            with idx.locked(timeout_s=0.2):
                pytest.fail("taken while another holds it")
        assert time.time() - t0 < 10  # it gave up; never waited for the holder
    finally:
        h.release()
    with idx.locked(timeout_s=0.2):  # free now: taken
        assert idx._depth() == 1


def test_the_wait_set_on_the_index_applies_to_every_lock_it_takes(tmp_path):
    idx = Index(tmp_path / "index", lock_timeout_s=0.1)
    h = Holder(idx.root)
    try:
        with pytest.raises(IndexBusy):
            with idx.locked():
                pass
    finally:
        h.release()


def test_a_lock_already_held_through_the_same_index_is_taken_again_at_once(tmp_path):
    idx = Index(tmp_path / "index")
    with idx.locked(timeout_s=0.1):
        with idx.locked(timeout_s=0.1):
            assert idx._depth() == 2


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "1"])
def test_a_wait_must_be_a_positive_number_of_seconds(tmp_path, bad):
    with pytest.raises(ValueError, match="timeout_s must be a positive number of seconds"):
        Index(tmp_path / "index").locked(timeout_s=bad)
    with pytest.raises(ValueError, match="timeout_s must be a positive number of seconds"):
        Index(tmp_path / "index", lock_timeout_s=bad)


def test_a_stop_signal_ends_the_wait_at_once_while_another_still_holds_the_lock(tmp_path):
    """Live lane: with the stop signals blocked on the main thread (a scope is open), a blocking flock never ran
    the signal's handler, so a stopped station waited for whoever held the lock. The wait polls: the stop's
    interrupt lands between tries, and nothing is left held."""
    idx = Index(tmp_path / "index")
    h = Holder(idx.root)
    safety = threading.Timer(30, h.release)  # never leave the test hanging
    safety.start()
    try:
        with stop_signals.watching():
            threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
            t0 = time.time()
            with pytest.raises(KeyboardInterrupt):
                with idx.locked(timeout_s=60):
                    pytest.fail("taken while another holds it")
            waited = time.time() - t0
        still_held = safety.is_alive()
    finally:
        safety.cancel()
        if not h.f.closed:
            h.release()
    assert still_held and waited < 10
    assert idx._depth() == 0
    with idx.locked(timeout_s=1):  # nothing of the stopped wait is held
        pass
