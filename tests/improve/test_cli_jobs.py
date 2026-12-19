"""``rplat jobs``: run by config, resume, list (state, cost so far, anything still running), sweep; exit codes."""

from __future__ import annotations

import json

import pytest
from b14_kit import MEM, SCRIPT
from typer.testing import CliRunner

from rplat.cli import build_app


@pytest.fixture
def cli(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "compute.yaml").write_text("targets:\n  gpu:\n    adapter: fake_cloud\n    options: {usd_per_hour: 36}\n")
    (home / "improve.yaml").write_text('spend:\n  total_cap: "5.00"\n  ask_above: "5.00"\n')
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")

    def run(*args, code=0):
        r = CliRunner().invoke(build_app(), [str(a) for a in args])
        assert r.exit_code == code, r.output
        return r

    return run


def train(*extra, steps=40):
    return [
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "fit",
        "--max-seconds",
        "60",
        "--member",
        MEM,
        *extra,
        "--",
        "python",
        SCRIPT,
        str(steps),
        "10",
        "0.02",
    ]


def test_a_dropped_run_resumes_and_list_shows_both_attempts_and_nothing_running(cli):
    r = cli(*train("--inject-drop-after-checkpoints", "2", "--json"))
    d = json.loads(r.stdout)
    assert d["state"] == "succeeded" and [a["dropped"] for a in d["attempts"]] == [True, False]
    assert d["attempts"][1]["resumed_from"]
    out = cli("jobs", "list").stdout
    assert "succeeded" in out and "attempt 1 failed (dropped)" in out and "attempt 2 succeeded" in out
    assert out.rstrip().endswith("still running:\n  nothing")
    led = cli("ledger", "--json").stdout
    assert [x["kind"] for x in json.loads(led)["rows"]] == ["estimate", "actual", "estimate", "actual"]


def test_an_ignored_terminate_is_asked_again(cli):
    """--inject-leak: the provider ignores the runner's first terminate; the teardown asks again and it stops."""
    out = cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "leak",
        "--max-seconds",
        "10",
        "--member",
        MEM,
        "--inject-leak",
        "--teardown-s",
        "3",
        "--",
        "true",
    ).stdout
    assert "succeeded" in out and "LEFTOVER" not in out
    assert "nothing" in cli("jobs", "list").stdout.split("still running:")[-1]


def test_a_leftover_is_shown_and_blocks_until_swept(cli, tmp_path):
    from rplat.adapters.compute.fake_cloud import FakeCloud
    from rplat.slots import JobSpec

    fc = FakeCloud(root=tmp_path / "home" / "work" / "compute" / "gpu", usd_per_hour=36)
    jid = fc.submit(JobSpec(name="stray", command=("sleep", "60"), max_cost_usd=1.0, max_seconds=60))  # unnamed
    try:
        out = cli("jobs", "sweep", code=1).stdout
        assert "no run's attempt names it" in out
        cli(*train(), code=2)  # a new paid run is refused while it bills
        out = cli("jobs", "sweep", "--terminate", "--teardown-s", "2").stdout
        assert "terminated ['i-" in out
        cli(*train())  # and paid runs go again
    finally:
        fc.cancel(jid)


def test_targets_and_refusals(cli):
    out = cli("jobs", "targets").stdout
    assert "gpu: fake_cloud (paid) (fake)  ready" in out
    cli("jobs", "run", "--on", "nope", "--name", "x", "--max-seconds", "5", "--member", MEM, "--", "true", code=2)
    cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "x",
        "--max-seconds",
        "5",
        "--member",
        MEM,
        "--env",
        "bad",
        "--",
        "true",
        code=2,
    )
    cli("jobs", "resume", "job_0000000000000000", "--member", MEM, code=2)


def test_above_the_threshold_it_waits(cli, tmp_path):
    (tmp_path / "home" / "improve.yaml").write_text('spend:\n  total_cap: "5.00"\n  ask_above: "0.10"\n')
    r = cli(*train("--json"), code=3)
    assert json.loads(r.stdout)["status"] == "waiting_approval"


def test_a_provider_that_cannot_be_read_is_not_reported_as_nothing_running(cli, monkeypatch):
    from rplat.adapters.compute.fake_cloud import FakeCloud

    def unreadable(self):
        raise RuntimeError("provider list failed")

    monkeypatch.setattr(FakeCloud, "resources", unreadable)
    out = cli("jobs", "list", code=1).output
    assert "could not be checked" in out and "nothing" not in out.split("still running:")[-1]
    assert "provider list failed" in cli("jobs", "sweep", code=1).output
    assert "could not be read" in cli(*train(), code=2).output


def test_a_teardown_the_provider_cannot_confirm_exits_1_and_says_so(cli, monkeypatch):
    """Live lane g_provider (list fails only at teardown): jobs run printed succeeded, exit 0, actual None, no
    alert."""
    from rplat.adapters.compute.fake_cloud import FakeCloud

    real_res, real_status = FakeCloud.resources, FakeCloud.status
    ended = {"yes": False}

    def resources(self):
        if ended["yes"]:
            raise RuntimeError("provider list failed (injected)")
        return real_res(self)

    def status(self, jid):
        st = real_status(self, jid)
        ended["yes"] = ended["yes"] or st.done
        return st

    monkeypatch.setattr(FakeCloud, "resources", resources)
    monkeypatch.setattr(FakeCloud, "status", status)
    r = cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "fit",
        "--max-seconds",
        "10",
        "--member",
        MEM,
        "--teardown-s",
        "1",
        "--json",
        "--",
        "true",
        code=1,
    )
    d = json.loads(r.stdout)
    (a,) = d["attempts"]
    assert a["actual_id"] is None and "could not be read" in a["teardown_unconfirmed"]
    assert "teardown is unconfirmed" in d["reason"]
    monkeypatch.setattr(FakeCloud, "resources", real_res)
    alerts = json.loads(cli("jobs", "list", "--json").stdout)["alerts"]
    assert any("teardown could not be confirmed" in x["data"]["why"] for x in alerts)
    text = cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "fit",
        "--max-seconds",
        "10",
        "--member",
        MEM,
        "--teardown-s",
        "1",
        "--",
        "true",
    ).stdout
    assert "TEARDOWN UNCONFIRMED" not in text
