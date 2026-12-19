"""``rplat checkpoint latency`` measures on this host and records it; ``rplat run --checkpoint`` runs only after."""

import json

from a10_kit import RATE
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.improve import latency as lat
from rplat.schema import Checkpoint


def cli(trained, monkeypatch, *args):
    monkeypatch.setenv("RPLAT_HOME", str(trained.platform.home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    return CliRunner().invoke(build_app(), list(args))


def test_latency_then_run(trained, monkeypatch):
    ck = trained.outcome.checkpoint.id
    r = cli(trained, monkeypatch, "run", "--station", "sim6", "--checkpoint", ck, "--episode-s", "0.3")
    assert r.exit_code == 2 and "no latency result for this host" in r.output
    r = cli(trained, monkeypatch, "checkpoint", "latency", ck, "--calls", "200", "--json")
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["host"] == lat.host_id() and out["calls"] == 200 and out["budget_ms"] == 500.0 / RATE
    assert lat.latency_problem(trained.platform.meta.get(Checkpoint, ck), rate_hz=RATE) is None
    r = cli(trained, monkeypatch, "run", "--station", "sim6", "--checkpoint", ck, "--episode-s", "0.3", "--json")
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["checkpoint_id"] == ck and out["episodes"][0]["end_reason"] == "finished"


def test_run_refuses_settings_the_checkpoint_was_not_trained_for(trained, monkeypatch):
    ck = trained.outcome.checkpoint.id
    assert cli(trained, monkeypatch, "checkpoint", "latency", ck, "--calls", "200").exit_code == 0
    r = cli(trained, monkeypatch, "run", "--station", "sim6", "--checkpoint", ck, "--steps-per-call", "2")
    assert r.exit_code == 2 and "steps per call" in r.output
    r = cli(trained, monkeypatch, "run", "--station", "sim6", "--checkpoint", ck, "--policy", "scripted")
    assert r.exit_code == 2 and "bc_mlp" in r.output


def test_latency_refuses_an_unknown_or_tampered_checkpoint(trained, monkeypatch):
    r = cli(trained, monkeypatch, "checkpoint", "latency", "ck_0000000000000000")
    assert r.exit_code == 2
    key = trained.outcome.checkpoint.artifact_key
    trained.platform.blob.put(key, trained.platform.blob.get(key)[:-1] + b"\x01")
    r = cli(trained, monkeypatch, "checkpoint", "latency", trained.outcome.checkpoint.id)
    assert r.exit_code == 2 and "sha256" in r.output
    assert not any(
        k.startswith("latency/") for k in trained.platform.meta.get(Checkpoint, trained.outcome.checkpoint.id).metrics
    )
