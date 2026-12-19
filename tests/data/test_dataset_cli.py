"""`rplat data revise`, `lineage`, `add` and `audit`: exit codes, what they print, what they log."""

import json
import re

import pytest
import yaml
from dataset_helpers import EpSpec, record_session
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.index import Index
from rplat.data.revision import REFUSAL_EVENT
from rplat.platform import Platform
from rplat.schema import DatasetRevision, Episode, Event, new_id

runner = CliRunner()


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def made(tmp_path, home):
    ws = new_id("ws")
    made_ = [record_session(tmp_path / f"a{k}.mcap", [EpSpec() for _ in range(2)], ws=ws) for k in range(4)]
    ids = made_[0][1]  # the first session is the held-out one; the rest split by session
    recipe = {
        "name": "cli-rev",
        "task": new_id("task"),
        "sessions": [str(p) for p, _ in made_],
        "held_out": {"episodes": ids[:1]},
        "steps": [
            {"step": "integrity"},
            {"step": "trim_idle"},
            {"step": "curate"},
            {"step": "split", "params": {"eval_fraction": 0.34}},
            {"step": "stats"},
        ],
    }
    f = tmp_path / "recipe.yaml"
    f.write_text(yaml.safe_dump(recipe))
    return f, ids, recipe


def test_revise_prints_the_revision_and_stores_it(made, home):
    f, ids, _ = made
    code, out = run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))
    assert code == 0, out
    d = json.loads(out)
    assert d["name"] == "cli-rev" and d["episodes"] == 6 + 2 and d["eval"] >= 2 and d["stats_id"]
    rev = Platform().meta.get(DatasetRevision, d["revision_id"])
    assert rev.digest == d["digest"] and len(d["revisions"]) == 5
    assert set(ids[:2]) <= set(rev.episodes_in("eval"))  # the held-out ones are only scored


def test_lineage_walks_back_to_the_raw_session(made):
    f, ids, _ = made
    d = json.loads(run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))[1])
    code, out = run("data", "lineage", d["revision_id"])
    assert code == 0
    for op in ("split", "curate", "trim_idle", "integrity", "select"):
        assert op in out
    assert d["revision_id"] in out and "raw sessions:" in out and "sha256" in out
    code, out = run("data", "lineage", "ds_aaaaaaaaaaaaaaaa")
    assert code == 2 and "no dataset revision" in out


def test_adding_a_held_out_episode_exits_1_and_is_logged(made):
    f, ids, _ = made
    d = json.loads(run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))[1])
    code, out = run("data", "add", d["revision_id"], ids[0])
    assert code == 1 and "refused" in out and "held-out" in out
    log = Platform().meta.find(Event, type=REFUSAL_EVENT)
    assert len(log) == 1 and ids[0] in log[0].data["episode_ids"]
    # a revision with the same episode is not made
    assert len(Platform().meta.find(DatasetRevision, name="cli-rev")) == 1


def test_adding_a_fine_episode_makes_a_new_revision(made, tmp_path):
    f, ids, recipe = made
    d = json.loads(run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))[1])
    # another session of the same workspace, indexed so its episode can be named
    from rplat.data.session import SessionReader

    ws = Index(tmp_path / "home" / "index").sessions()[0].workspace_id
    path, (extra,) = record_session(tmp_path / "b.mcap", [EpSpec()], ws=ws)
    Index(tmp_path / "home" / "index").ingest(path)
    code, out = run("--json", "data", "add", d["revision_id"], extra, "--raw-dir", str(tmp_path))
    assert code == 0, out
    assert json.loads(out)["parent_id"] == d["revision_id"] and SessionReader(path)


def test_audit_passes_a_clean_revision_and_names_a_finding_otherwise(made, tmp_path):
    f, ids, _ = made
    d = json.loads(run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))[1])
    code, out = run("data", "audit", d["revision_id"])
    assert code == 0 and "audit pass" in out
    meta = Platform().meta
    trained = meta.get(Episode, meta.get(DatasetRevision, d["revision_id"]).episodes_in("train")[0])
    Index(tmp_path / "home" / "index").add_label(trained.derived_from, "validity_flag", "invalid")
    code, out = run("data", "audit", d["revision_id"])
    # the trained episode is a trim: its captured source is now flagged
    assert code == 1 and "invalid" in out


def test_a_bad_recipe_exits_2_and_names_the_problem(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text(
        yaml.safe_dump(
            {
                "name": "x",
                "task": new_id("task"),
                "sessions": ["a.mcap"],
                "steps": [{"step": "trim_idle", "params": {"sessions": {}}}],
            }
        )
    )
    code, out = run("data", "revise", "--recipe", str(f))
    assert code == 2 and "runner supplies" in out
    f.write_text(
        yaml.safe_dump({"name": "x", "task": new_id("task"), "sessions": ["a.mcap"], "steps": [{"step": "nope"}]})
    )
    code, out = run("data", "revise", "--recipe", str(f))
    assert code == 2 and "no pipeline step" in out
