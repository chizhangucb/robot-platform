"""B05: a real Ctrl-C (SIGINT to this process) at any point of a rescue run's finalization. The run's first one waits
until the desk is closed and the session is sealed, indexed and labelled, then the run ends interrupted; a second
one ends it at once and names what is not labelled. Real signals, so this module runs on its own (it names the
loop's jitter step, which marks it ``timing`` for CI)."""
import pytest

from rplat.data.index import Index
from rplat.platform import Platform
from rplat.rescue.escalation import Ladder, sim_availability
from rplat.rescue.queue import RescueQueue
from rplat.rescue.takeover import TakeoverSettings
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import FILE_INDEXED

WS = snap.LOCAL_WORKSPACE_ID


def stored(home, session_id):
    return {e.id: e for e in Index(home / "index").episodes(session_id)}




def sigint():
    import os
    import signal

    os.kill(os.getpid(), signal.SIGINT)


def ctrl_c_at(monkeypatch, where, times=1):
    """Send a real SIGINT to this process the first ``times`` calls of ``where`` (module, attribute), before the real
    call runs."""
    import importlib

    mod, attr = where
    mod = importlib.import_module(mod)
    real, sent = getattr(mod, attr), []

    def wrapped(*a, **kw):
        if len(sent) < times:
            sent.append(attr)
            sigint()
        return real(*a, **kw)

    monkeypatch.setattr(mod, attr, wrapped)
    return sent


def short_run(home, name, **kw):
    from rplat.rescue import escalation as esc

    p = Platform.ephemeral(home)
    reset_stations()
    try:
        return esc.run_rescue_session(p, SimWiring(station=name, control_hz=50.0), workspace_id=WS,
                                      queue=RescueQueue(p.meta, WS), ladder=Ladder(sim_availability(in_episode=False)),
                                      rescuer=None, settings=TakeoverSettings(leader_drive=True),
                                      sim_time=True, threaded=False, allow_fakes=True, **{"episodes": 1,
                                                                                           "episode_s": 0.5, **kw})
    finally:
        reset_stations()


def labelled(e):
    return e.failure_label is not None or e.outcome != "unknown" or "needs_review" in e.validity_flags


FINALIZATION = [("rplat.rescue.escalation", "_Desk.close"), ("rplat.station.loop", "end_session"),
                ("rplat.rescue.queue", "RescueQueue.open"), ("rplat.station.loop", "index_session"),
                ("rplat.rescue.escalation", "_file_facts"), ("rplat.data.index", "Index.add_label"),
                ("rplat.station.loop", "jitter"), ("rplat.rescue.takeover", "handover_report")]


@pytest.mark.parametrize("where", FINALIZATION, ids=[w[1] for w in FINALIZATION])
def test_a_first_ctrl_c_anywhere_in_finalization_waits_until_the_session_is_sealed_indexed_and_labelled(
        tmp_path, monkeypatch, where):
    import importlib

    from rplat.station.loop import SessionInterrupted

    mod, attr = where
    if "." in attr:  # a method: patch it on its class
        cls, meth = attr.split(".")
        owner = getattr(importlib.import_module(mod), cls)
        real, sent = getattr(owner, meth), []

        def wrapped(*a, **kw):
            if not sent:
                sent.append(attr)
                sigint()
            return real(*a, **kw)

        monkeypatch.setattr(owner, meth, wrapped)
    else:
        sent = ctrl_c_at(monkeypatch, where)
    home = tmp_path / "home"
    with pytest.raises(SessionInterrupted) as e:
        short_run(home, "sim6-f", episodes=2)
    monkeypatch.undo()
    out = e.value.result
    assert sent == [attr] and out.file_state == FILE_INDEXED, (sent, out.file_state, out.stopped)
    rows = Index(home / "index").episodes(out.session_id)
    assert len(rows) == 2 and all(labelled(r) for r in rows), [(r.id, r.outcome, r.failure_label) for r in rows]
    assert [r.outcome for r in rows] == [ep.outcome for ep in out.episodes]  # every write landed, both episodes


def test_a_second_ctrl_c_in_finalization_ends_the_run_and_names_what_is_not_labelled(tmp_path, monkeypatch):
    from rplat.rescue import escalation as esc
    from rplat.station.loop import SessionInterrupted

    real_close, real_facts = esc._Desk.close, esc._file_facts

    def close(self, *a, **kw):  # the first Ctrl-C: it waits
        sigint()
        return real_close(self, *a, **kw)

    def facts(*a, **kw):  # the second: out now, before any label
        sigint()
        return real_facts(*a, **kw)

    monkeypatch.setattr(esc._Desk, "close", close)
    monkeypatch.setattr(esc, "_file_facts", facts)
    home = tmp_path / "home"
    with pytest.raises(SessionInterrupted) as e:
        short_run(home, "sim6-g", episodes=2)
    monkeypatch.undo()
    out = e.value.result
    assert out.file_state == FILE_INDEXED  # the seal and the index landed before the second Ctrl-C
    rows = Index(home / "index").episodes(out.session_id)
    assert len(rows) == 2 and not any(r.failure_label or r.outcome != "unknown" for r in rows)
    assert "not labelled" in out.stopped and all(r.id in out.stopped for r in rows), out.stopped


def test_a_second_ctrl_c_while_labelling_lands_after_that_episode_s_writes(tmp_path, monkeypatch):
    from rplat.rescue import escalation as esc
    from rplat.station.loop import SessionInterrupted

    real_close, real_label, calls = esc._Desk.close, Index.add_label, []

    def close(self, *a, **kw):  # the first Ctrl-C waits
        sigint()
        return real_close(self, *a, **kw)

    def add_label(self, episode_id, key, value, **kw):
        if not calls:
            sigint()  # the second: held to the end of this episode's writes, then the run ends
        calls.append((episode_id, key, value))
        return real_label(self, episode_id, key, value, **kw)

    monkeypatch.setattr(esc._Desk, "close", close)
    monkeypatch.setattr(Index, "add_label", add_label)
    home = tmp_path / "home"
    with pytest.raises(SessionInterrupted) as e:
        short_run(home, "sim6-l", episodes=2)
    monkeypatch.undo()
    out = e.value.result
    first, second = (stored(home, out.session_id)[ep.episode_id] for ep in out.episodes)
    assert calls and {c[0] for c in calls} == {first.id}  # the second episode was never started on
    assert first.outcome == out.episodes[0].outcome != "unknown" and labelled(first)  # all its writes landed
    assert second.outcome == "unknown" and second.failure_label is None
    assert second.id in out.stopped and "not labelled" in out.stopped, out.stopped
