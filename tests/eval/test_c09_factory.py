"""C09 factory metrics: cycle time, throughput and interventions per hour, idle gaps kept, missing times named."""

from __future__ import annotations

import json

import pytest
from _helpers.judge_kit import PERIOD, write_session
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.index import Index
from rplat.eval.factory import Cycle, FactoryRefused, from_index, metrics
from rplat.platform import Platform

S = 1_000_000_000
H = 3600 * S


def cyc(i, start_s, dur_s, outcome="success", interventions=0, session="ses_a"):
    start = None if start_s is None else int(start_s * S)
    end = None if start is None or dur_s is None else start + int(dur_s * S)
    return Cycle(f"ep_{i:016d}", session, start, end, "finished", outcome, interventions)


def test_cycle_time_throughput_and_interventions():
    cs = [cyc(i, i * 360, 10 + i, interventions=i % 2) for i in range(10)]  # 10 cycles over 3240 + 19 s
    m = metrics(cs)
    assert m.cycle_time_s["p50"] == pytest.approx(14.5) and m.cycle_time_s["max"] == pytest.approx(19)
    assert m.cycle_time_s["p90"] == pytest.approx(18.1) and m.cycle_time_s["mean"] == pytest.approx(14.5)
    hours = (9 * 360 + 19) / 3600
    assert m.hours == pytest.approx(hours)
    assert m.throughput_per_h == pytest.approx(10 / hours) and m.interventions == 5
    assert m.interventions_per_h == pytest.approx(5 / hours) and m.complete


def test_idle_gaps_are_kept_never_squashed():
    tight = metrics([cyc(0, 0, 10), cyc(1, 10, 10)])
    gappy = metrics([cyc(0, 0, 10), cyc(1, 3600, 10)])
    assert tight.hours == pytest.approx(20 / 3600) and gappy.hours == pytest.approx(3610 / 3600)
    assert gappy.throughput_per_h < tight.throughput_per_h / 100


def test_cycle_time_counts_successes_and_throughput_counts_only_successes():
    m = metrics([cyc(0, 0, 10), cyc(1, 20, 50, "failure"), cyc(2, 80, 20, "unknown")])
    assert m.cycle_time_s["max"] == pytest.approx(10) and m.successes == 1 and m.unknown == 1
    assert m.throughput_per_h == pytest.approx(1 / (100 / 3600))
    assert any("no decided outcome" in r for r in m.reasons) and m.complete


def test_an_untimed_episode_is_left_out_named_and_incomplete():
    m = metrics([cyc(0, 0, 10), cyc(1, None, None), cyc(2, 20, None)])
    assert m.timed == 1 and m.untimed == ("ep_0000000000000001", "ep_0000000000000002")
    assert not m.complete and "no start or end time" in m.reasons[0]


def test_sessions_add_their_own_hours():
    m = metrics([cyc(0, 0, 10, session="a"), cyc(1, 0, 20, session="b")])
    assert m.hours == pytest.approx(30 / 3600) and set(m.per_session) == {"a", "b"}


def test_takt_counts_slower_cycles():
    m = metrics([cyc(0, 0, 10), cyc(1, 20, 16), cyc(2, 40, 15)], takt_s=15)
    assert m.over_takt == 1


@pytest.mark.parametrize(
    "bad,why",
    [
        ([Cycle("ep_0000000000000000", "s", 10 * S, 5 * S, "finished", "success")], "ends before it starts"),
        ([cyc(0, 0, 1, interventions=-1)], "interventions"),
        ([cyc(0, 0, 1, interventions=True)], "interventions"),
        ([cyc(0, 0, 1, outcome="win")], "outcome"),
        ([cyc(0, 0, 1), cyc(0, 5, 1)], "listed twice"),
        ([], "no episodes"),
    ],
)
def test_bad_input_is_refused_by_name(bad, why):
    with pytest.raises(FactoryRefused, match=why):
        metrics(bad)


@pytest.mark.parametrize("takt", [0, -1, float("nan"), float("inf"), True, "15"])
def test_a_bad_takt_is_refused(takt):
    with pytest.raises(FactoryRefused, match="takt"):
        metrics([cyc(0, 0, 1)], takt_s=takt)


def test_float_times_are_untimed_not_guessed():
    c = Cycle("ep_0000000000000000", "s", 1.5, 3.0, "finished", "success")
    assert metrics([c]).untimed == ("ep_0000000000000000",)


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return Platform()


def test_from_the_index_with_takeovers_and_decided_outcomes(plat):
    sid, eps = write_session(plat, ["success", "failure", "success"], takeovers={0: 2, 2: 1}, frames=4, gap_ns=10 * S)
    idx = Index(plat.home / "index")
    idx.set_outcome(eps[0], "success")
    idx.set_outcome(eps[1], "failure")
    m = from_index(idx, [sid])
    assert m.episodes == 3 and m.successes == 1 and m.unknown == 1 and m.interventions == 3
    assert m.cycle_time_s["p50"] == pytest.approx(4 * PERIOD / S)
    span = 3 * 5 * PERIOD + 2 * PERIOD + 2 * 10 * S - PERIOD  # first start to last end, idle gaps kept
    assert m.hours == pytest.approx(span / H, rel=1e-6)


def test_from_the_index_refuses_unknown_and_mixed_workspace_sessions(plat):
    idx = Index(plat.home / "index")
    with pytest.raises(FactoryRefused, match="no session"):
        from_index(idx, ["ses_0000000000000000"])
    a, _ = write_session(plat, ["success"])
    b, _ = write_session(plat, ["success"], workspace_id="ws_00000000000000zz")
    with pytest.raises(FactoryRefused, match="workspace"):
        from_index(idx, [a, b])


def test_factory_cli(plat):
    sid, eps = write_session(plat, ["success", "success"], takeovers={1: 1})
    idx = Index(plat.home / "index")
    for e in eps:
        idx.set_outcome(e, "success")
    runner = CliRunner()
    r = runner.invoke(build_app(), ["factory", "--session", sid, "--takt", "60"])
    assert r.exit_code == 0, r.output
    assert "throughput" in r.output and "interventions 1" in r.output and "takt 60 s: 0" in r.output
    data = json.loads(runner.invoke(build_app(), ["--json", "factory", "--session", sid]).output)
    assert data["successes"] == 2 and data["complete"] is True
    r = runner.invoke(build_app(), ["factory", "--session", "ses_0000000000000000"])
    assert r.exit_code == 2 and "no session" in r.output


def test_a_takeover_on_a_shared_boundary_counts_once():
    """Grok self-check: a takeover with no episode id at the instant one episode ends and the next starts was
    counted in both."""
    from types import SimpleNamespace as N

    from rplat.eval.factory import cycles_from_index

    class Idx:
        def session(self, sid):
            return N(id=sid, workspace_id="ws_000000000000000a")

        def episodes(self, sid):
            return [
                N(
                    id="ep_0000000000000001",
                    index=0,
                    start_time_ns=0,
                    end_time_ns=100,
                    end_reason="finished",
                    outcome="success",
                ),
                N(
                    id="ep_0000000000000002",
                    index=1,
                    start_time_ns=100,
                    end_time_ns=200,
                    end_reason="finished",
                    outcome="success",
                ),
            ]

        def events(self, sid, type=None):
            return [
                N(episode_id=None, log_time_ns=100, data={"to": "correcting"}),
                N(episode_id="ep_0000000000000009", log_time_ns=150, data={"to": "correcting"}),
            ]

    cycles = cycles_from_index(Idx(), ["ses_0000000000000001"])
    assert sum(c.interventions for c in cycles) == 1
