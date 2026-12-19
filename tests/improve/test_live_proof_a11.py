"""A11 live proof, off by default (``RPLAT_A11_LIVE=1``; ``RPLAT_A11_LIVE_OUT=<dir>`` keeps the report and every
command's output there).

On one fresh home, through the ``rplat`` commands (in process, so the fake login's tokens live as long as the run):

1. 50 expert episodes on sim6 through A06's loop, an A03 revision of them (as A10's live proof).
2. Two rung 1 recipes through ``rplat recipe add``, ``rplat preflight`` and ``rplat queue run``: the A10 recipe
   (good) and the same with 5 training steps (worse). Local, $0, each with an estimate and an actual.
3. ``rplat checkpoint latency`` on both; ``rplat promote`` the good one, then the worse one, on sim6;
   ``rplat promotion check`` (rule in improve.yaml: success_rate, max_drop 0.1, 20 pairs, through
   ``run_sim_session`` and System 0). Pass: it restored the good checkpoint and logged the restore. ``rplat run``
   with no policy is refused before any promotion, then runs the promoted checkpoint after each promote and after
   the restore.
4. Spend: cap 20.00, ask above 5.00. A job quoted at 7.50 (a labelled test price: the job runs on this machine for
   free) is blocked; an agent key's ``rplat ledger approve`` is refused; a signed-in person's is recorded; the job
   then runs; a second yes to the same request is refused (``request_used``) and the job does not run again. A job
   quoted at 20.01 is refused before anyone is asked: it would pass the cap.
5. ``rplat advise`` on three canned A08 comparisons: continue, climb, stop. ``rplat ledger`` at the end.

Every timing has the load average next to it."""

from __future__ import annotations

import json
import os
import time
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from a10_kit import RATE, WS, build_revision
from typer.testing import CliRunner

pytestmark = pytest.mark.skipif(os.environ.get("RPLAT_A11_LIVE") != "1", reason="live proof: set RPLAT_A11_LIVE=1")

EXPERT = 50
STEPS = [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}]
A10_RECIPE = Path(__file__).with_name("bc.yaml")


def load():
    return [round(x, 2) for x in os.getloadavg()]


def test_a11_live_proof(tmp_path, monkeypatch):
    from a11_kit import better, people, same, worse

    from rplat.cli import build_app
    from rplat.cli import login as login_cli
    from rplat.improve.ledger import ApprovalNeeded, Estimate, SpendPolicy
    from rplat.improve.queue import JobRefused, submit
    from rplat.improve.recipe import RecipeConfig
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.schema import Event, new_id
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session

    out_dir = Path(os.environ.get("RPLAT_A11_LIVE_OUT") or tmp_path / "out")
    out_dir.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    p = Platform.ephemeral(home)
    log: list[str] = []
    report: dict = {"host_load_at_start": load()}

    def cli(*args, code=0, name=None):
        l0, t0 = load(), time.perf_counter()
        r = CliRunner().invoke(build_app(), [str(a) for a in args])
        secs, l1 = time.perf_counter() - t0, load()
        log.append(
            f"$ rplat {' '.join(str(a) for a in args)}\n{r.output.rstrip()}\n"
            f"[exit {r.exit_code}; {secs:.2f} s; load average {l0} before, {l1} after]\n"
        )
        assert r.exit_code == code, r.output
        if name:
            report.setdefault("timings", {})[name] = {"s": round(secs, 2), "load_before": l0, "load_after": l1}
        return r

    # 1. expert data
    t0, l0 = time.perf_counter(), load()
    sessions, seed = [], 0
    while True:
        reset_stations()
        r = run_sim_session(
            p,
            SimWiring(control_hz=RATE),
            episodes=10 if seed < EXPERT else 1,
            workspace_id=WS,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
            seed=seed,
            episode_s=12.0,
            policy_name="scripted",
        )
        assert r.stopped is None
        sessions.append(r.session_id)
        seed += len(r.episodes)
        if seed >= EXPERT:
            rev = build_revision(p, sessions, name=f"a11-live-{len(sessions)}", steps=STEPS)
            if len(rev.revision.episode_ids) >= EXPERT or seed > EXPERT + 10:
                break
    report["expert"] = {
        "episodes": len(rev.revision.episode_ids),
        "revision": rev.revision.id,
        "s": round(time.perf_counter() - t0, 1),
        "load_before": l0,
        "load_after": load(),
    }
    revision = rev.revision.id
    member = new_id("mem")

    # 2. recipes on rung 1, preflight, queue (local, free)
    a10 = yaml.safe_load(A10_RECIPE.read_text())
    good_d = {**a10, "key": "bc-sim6-good", "rung": 1}
    worse_d = {**a10, "key": "bc-sim6-worse", "rung": 1, "train": {**a10["train"], "steps": 5}}
    files = {}
    for name, d in (("good", good_d), ("worse", worse_d)):
        f = tmp_path / f"{name}.yaml"
        f.write_text(yaml.safe_dump(d))
        files[name] = f
        cli("recipe", "add", f)
    cli("preflight", "--recipe", files["good"], "--revision", revision, name="preflight")
    cks = {}
    for name in ("good", "worse"):
        r = cli(
            "queue",
            "run",
            "--recipe",
            files[name],
            "--revision",
            revision,
            "--member",
            member,
            "--json",
            name=f"queue_{name}",
        )
        cks[name] = json.loads(r.stdout)["checkpoint_id"]
    for name in ("good", "worse"):
        cli("checkpoint", "latency", cks[name], "--calls", "1000", name=f"latency_{name}")

    # 3. promote good, promote worse, regression check: restore
    settings = home / "improve.yaml"
    settings.write_text(
        'spend: {total_cap: "20.00", ask_above: "5.00"}\n'
        "regression: {metric: success_rate, max_drop: 0.1, pairs: 20, seed: 9000, episode_s: 12}\n"
    )

    def run_default(expect):
        """``rplat run`` with no policy: the station's promoted checkpoint drives the arm (A11 round 1)."""
        reset_stations()
        r = cli("run", "--station", "sim6", "--episodes", "1", "--seed", "77", "--json", name=f"run_default_{expect}")
        cli_out = json.loads(r.stdout)
        assert cli_out["stopped"] is None and cli_out["checkpoint_id"] == cks[expect], cli_out
        assert cli_out["selected_by"] == "promotion" and cli_out["promotion_id"]
        report.setdefault("runs_with_no_policy", []).append(
            {k: cli_out[k] for k in ("session_id", "checkpoint_id", "selected_by", "promotion_id")}
            | {"expected": expect, "ticks": cli_out["episodes"][0]["ticks"]}
        )

    r = cli("run", "--station", "sim6", "--episodes", "1", code=2)
    assert "no promoted checkpoint" in r.output
    cli("promote", cks["good"], "--station", "sim6", "--member", member, name="promote_good")
    run_default("good")
    cli("promote", cks["worse"], "--station", "sim6", "--member", member, name="promote_worse")
    run_default("worse")
    reset_stations()
    r = cli("promotion", "check", "--station", "sim6", "--member", member, "--json", code=3, name="regression_check")
    check = json.loads(r.stdout)
    report["check"] = check
    assert check["status"] == "regressed" and check["restored_promotion_id"]
    restore = p.meta.get(Event, check["restore_event_id"])
    assert restore.type == "promotion_restored" and restore.data["to_checkpoint_id"] == cks["good"]
    report["restore_event"] = restore.model_dump(mode="json")
    hist = cli("promotion", "history", "--station", "sim6")
    assert f"default {cks['good']}" in hist.output
    run_default("good")  # after the restore

    # 4. a person's yes above the threshold; the cap
    ppl = people(p.meta, WS)
    monkeypatch.setattr(login_cli, "_login", lambda: ppl.login)
    policy = SpendPolicy.load(home)
    cfg = RecipeConfig.load(files["worse"])
    price = "test price for the live proof: this job runs on this machine for free (actual 0)"

    def quote(amount):
        return Estimate(Decimal(amount), "USD", "local", "local job, rung 1 bc", price)

    def blocked(amount, request=None):
        with pytest.raises(ApprovalNeeded) as e:
            submit(
                p,
                cfg,
                revision_id=revision,
                member_id=member,
                workspace_id=WS,
                policy=policy,
                quote=quote(amount),
                request_id=request,
            )
        log.append(f"queue: {amount} USD job -> waiting_approval: {e.value}\n")
        return e.value.request_id

    req = blocked("7.50")
    assert blocked("7.50", req) == req  # still blocked: no yes yet
    monkeypatch.setenv("RPLAT_TOKEN", ppl.agent)
    r = cli("ledger", "approve", req, code=2)
    assert "agent_cannot_approve" in r.output
    monkeypatch.setenv("RPLAT_TOKEN", ppl.alice)
    cli("ledger", "approve", req)
    res = submit(
        p,
        cfg,
        revision_id=revision,
        member_id=member,
        workspace_id=WS,
        policy=policy,
        quote=quote("7.50"),
        request_id=req,
    )
    log.append(
        f"queue: 7.50 USD job with the yes -> {res.status}, estimate {res.estimate.id} "
        f"{res.estimate.amount}, actual {res.actual.amount}\n"
    )
    assert res.status == "succeeded"
    with pytest.raises(JobRefused, match="would pass the cap") as e:  # refused before anyone is asked
        submit(p, cfg, revision_id=revision, member_id=member, workspace_id=WS, policy=policy, quote=quote("20.01"))
    log.append(f"queue: 20.01 USD job -> refused before any request: {e.value}\n")
    approved_again = cli("ledger", "approve", req, code=2)  # a second yes to a used request: refused (CHI-1024)
    assert "request_used" in approved_again.output
    with pytest.raises(JobRefused, match="already used by another job") as e:
        submit(
            p,
            cfg,
            revision_id=revision,
            member_id=member,
            workspace_id=WS,
            policy=policy,
            quote=quote("7.50"),
            request_id=req,
        )
    log.append(
        f"queue: 7.50 USD job again on the used request after a second yes ({approved_again.exit_code}) "
        f"-> refused: {e.value}\n"
    )
    monkeypatch.delenv("RPLAT_TOKEN")

    # 5. the advisor on three canned comparisons, and the ledger
    verdicts = {}
    for name, (canned, rung) in {"better": (better, 1), "same": (same, 1), "worse_top": (worse, 2)}.items():
        c = canned(meta=p.meta, ws=WS)
        r = cli("advise", c.c.id, "--rung", rung, "--json")
        cli("advise", c.c.id, "--rung", rung)
        verdicts[name] = json.loads(r.stdout)["verdict"]
    cli("advise", check["comparison_id"], "--rung", 1)
    report["verdicts"] = verdicts
    assert verdicts == {"better": "continue", "same": "climb", "worse_top": "stop"}
    led = cli("ledger")
    report["ledger"] = json.loads(cli("ledger", "--json").stdout)
    report["host_load_at_end"] = load()

    (out_dir / "a11-live.txt").write_text("\n".join(log))
    (out_dir / "a11-live.json").write_text(json.dumps(report, indent=2, default=str))
    print(led.output)
