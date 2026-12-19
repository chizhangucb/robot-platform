"""An import, and a rebuild, stopped at every step: fault injection, not timing (round 2, coordinator ruling 1).

Every call that changes the disk (``os.replace``, ``os.rename``, ``os.unlink``, ``os.rmdir``, ``os.mkdir``,
``os.open``, ``os.fsync``, ``shutil.rmtree`` and each parquet table written) is a step. For each step ``k`` the run is
stopped right before it, two ways:

- ``interrupt``: a ``KeyboardInterrupt`` at step ``k``; everything after it runs (the import's own cleanup);
- ``crash``: the process dies at step ``k``: that step and every later one fails, so no cleanup lands, and the OS
  drops the locks (closing a file needs no step).

Afterwards the state must be one of two: the import is wholly in (every session, its invalid labels, its raw files)
or wholly out. Then the next import sweeps what is left, and a rebuild from raw alone agrees."""

import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from rplat.data.import_journal import COMMITTED, journal_dir, read_journal
from rplat.data.index import Index
from rplat.data.session import sha256_file
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.schema import new_id
from rplat.slots import SourceEpisode, SourceFrame

HZ = 30.0
PROV = {"provenance": "test:crash@1"}
WS, STA, SNAP = new_id("ws"), new_id("sta"), new_id("snap")


class Stop(BaseException):
    """The fault. A BaseException, like a kill or Ctrl-C: no ``except Exception`` catches it."""


def ep(frozen=False):
    frames = []
    for i in range(30):
        q = np.zeros(3) if frozen else np.array([0.01 * i, 0.02 * i, 0.03 * i])
        a = np.array([0.5 * i] * 3) if frozen else q + 0.01
        frames.append(
            SourceFrame(
                time_ns=i * 33_333_333, observations={"arm/joint_states": q}, control_source="human", action=tuple(a)
            )
        )
    return SourceEpisode(
        source="real",
        frames=tuple(frames),
        action_names=("arm/a", "arm/b", "arm/c"),
        task="t",
        rights={"license": "mit", "origin": "test"},
    )


STEPS = [
    (os, "replace"),
    (os, "rename"),
    (os, "unlink"),
    (os, "rmdir"),
    (os, "mkdir"),
    (os, "open"),
    (os, "fsync"),
    (shutil, "rmtree"),
    (pq, "write_table"),
]


@contextmanager
def faults(at: int | None, mode: str, log: list[str]):
    """Count every step; stop at step ``at`` (1-based) as ``mode`` says. ``at=None`` counts only."""
    real = {(m, n): getattr(m, n) for m, n in STEPS}
    state = {"n": 0, "dead": False}

    def wrap(m, n):
        fn = real[(m, n)]

        def step(*a, **k):
            if n == "open" and len(a) > 1 and not (a[1] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
                return fn(*a, **k)  # opening to read (or to fsync a folder) changes nothing
            state["n"] += 1
            what = a[1] if n == "write_table" else (a[0] if a else "")
            log.append(f"{n} {Path(what).name if isinstance(what, (str, Path)) else 'fd'}")
            if state["dead"] or (at is not None and state["n"] == at):
                state["dead"] = state["dead"] or mode == "crash"
                raise Stop(f"step {state['n']}")
            return fn(*a, **k)

        return step

    for m, n in STEPS:
        setattr(m, n, wrap(m, n))
    try:
        yield state
    finally:
        for (m, n), fn in real.items():
            setattr(m, n, fn)


def target(raw):
    return Target(WS, STA, SNAP, "ab" * 32, raw)


def import_once(raw, idx, eps):
    written = write_sessions(eps, target(raw), PROV, nominal_hz=HZ)
    return written, index_and_gate_all(written, idx)


def check(raw: Path, idx: Index, want: set[str], bad_eps: set[str]):
    """The index lists exactly ``want``, each with its raw file and bytes, every bad episode flagged invalid."""
    sessions = {s.id: s for s in idx.sessions()}
    assert set(sessions) == want
    for s in sessions.values():
        p = raw / Path(s.raw_log_key).name
        assert p.exists() and sha256_file(p) == s.raw_sha256
    for e in idx.episodes():
        assert ("invalid" in e.validity_flags) == (e.id in bad_eps), e.id


def failing(raw: Path, idx: Index) -> set[str]:
    """The episodes the integrity gate fails, read from the raw files."""
    from rplat.data.gate import gate_session

    out = set()
    for s in idx.sessions():
        report = gate_session(raw / Path(s.raw_log_key).name)
        out |= {e.id for e in idx.episodes(s.id) if report.failed_for(e.id)}
    return out


def count_steps() -> int:
    from tempfile import TemporaryDirectory

    log: list[str] = []
    with TemporaryDirectory() as t:
        with faults(None, "count", log):
            import_once(Path(t) / "raw", Index(Path(t) / "index"), [ep(), ep(frozen=True)])
    return len(log)


N_IMPORT = count_steps()


@pytest.mark.parametrize("mode", ["interrupt", "crash"])
def test_an_import_stopped_at_every_step_is_all_in_or_all_out_and_the_next_import_sweeps(tmp_path, mode):
    assert N_IMPORT > 20  # the import really is many steps
    table = []
    for k in range(1, N_IMPORT + 2):  # the last one never fires: the run completes
        raw, index = tmp_path / f"{k}" / "raw", tmp_path / f"{k}" / "index"
        idx = Index(index)
        log: list[str] = []
        eps = [ep(), ep(frozen=True)]
        stopped = None
        with faults(k, mode, log):
            try:
                written = write_sessions(eps, target(raw), PROV, nominal_hz=HZ)
                index_and_gate_all(written, idx)
            except Stop as e:
                stopped = str(e)
        # the state right after: all in, or all out
        fresh = Index(index)
        ids = {s.id for s in fresh.sessions()}
        a_files = {p.name for p in raw.glob("*.mcap")}
        if ids:
            assert len(ids) == 2, (k, log[-1])
            check(raw, fresh, ids, failing(raw, fresh))  # the failing episode came in with its label
        # the next import sweeps whatever is left of a stopped one, and only that
        b_written, _ = import_once(raw, fresh, [ep()])
        after = {s.id for s in fresh.sessions()}
        assert after == ids | {b_written[0].session_id}, (k, log[-1])
        assert {p.name for p in raw.glob("*.mcap")} == {Path(fresh.session(s).raw_log_key).name for s in after}
        assert not list(raw.glob(".staging-*")), (k, log[-1])
        journals = sorted(journal_dir(raw).glob("*")) if journal_dir(raw).exists() else []
        assert all(p.suffix == ".json" and read_journal(raw, p.stem).state == COMMITTED for p in journals), (
            k,
            [p.name for p in journals],
        )
        # a rebuild of a lost index from raw alone agrees
        again = Index(tmp_path / f"{k}" / "rebuilt")
        assert set(again.rebuild(raw)) == after and again.swept == []
        check(raw, again, after, failing(raw, again))
        table.append((k, log[k - 1] if stopped else "(ran to the end)", "in" if ids else "out", len(a_files)))
    print(
        "\n".join(f"step {k:>3} {what:<40} import {state:<3} raw files after stop {n}" for k, what, state, n in table)
    )
    assert {state for _, _, state, _ in table} == {"in", "out"}  # both sides of the commit point were hit


def committed_raw(tmp_path):
    raw = tmp_path / "raw"
    written, _ = import_once(raw, Index(tmp_path / "lost"), [ep(), ep(frozen=True)])
    return raw, {w.session_id for w in written}


@pytest.mark.parametrize("mode", ["interrupt", "crash"])
def test_a_rebuild_stopped_at_every_step_leaves_the_old_index_or_the_new_one(tmp_path, mode):
    raw, ids = committed_raw(tmp_path)
    log: list[str] = []
    with faults(None, "count", log):
        Index(tmp_path / "count").rebuild(raw)
    n = len(log)
    assert n >= 8
    for k in range(1, n + 1):
        idx = Index(tmp_path / f"idx{k}")
        with faults(k, mode, []):
            try:
                idx.rebuild(raw)
            except Stop:
                pass
        fresh = Index(tmp_path / f"idx{k}")
        got = {s.id for s in fresh.sessions()}
        assert got in (set(), ids), k
        if got:
            assert sum("invalid" in e.validity_flags for e in fresh.episodes()) == 1, k
        assert set(fresh.rebuild(raw)) == ids  # and the next rebuild finishes the job
        assert sum("invalid" in e.validity_flags for e in fresh.episodes()) == 1
