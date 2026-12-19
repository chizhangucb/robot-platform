"""`rplat session show`: streams with their rates, and episodes."""

import json
import re

from data_helpers import new_writer, record_episode
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.index import Index

runner = CliRunner()


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


def make(tmp_path):
    w, clock = new_writer(tmp_path / "s.mcap")
    ep1, nxt = record_episode(w, clock, steps=30)
    ep2, nxt = record_episode(w, clock, steps=12, step0=nxt)
    w.close()
    idx = Index(tmp_path / "index")
    idx.ingest(tmp_path / "s.mcap")
    idx.set_outcome(ep1, "success")
    return w.meta.session_id, ep1, ep2


def test_show_lists_streams_rates_and_episodes(tmp_path):
    ses, ep1, ep2 = make(tmp_path)
    code, out = run("session", "show", ses, "--index", str(tmp_path / "index"))
    assert code == 0
    assert f"session {ses}" in out and "mode sim" in out and "sealed" in out and "2 episodes" in out
    assert "/arm/follower/joint_states" in out and "/camera/cam_top/image/compressed" in out
    assert re.search(r"/arm/follower/joint_states\s+44 msgs\s+30\.\d Hz", out)
    assert f"#0 {ep1}  success" in out and "30 frames" in out and f"#1 {ep2}  unknown" in out and "12 frames" in out


def test_show_with_json_and_from_the_file_directly(tmp_path):
    ses, ep1, ep2 = make(tmp_path)
    code, out = run("--json", "session", "show", ses, "--index", str(tmp_path / "index"))
    d = json.loads(out)
    assert code == 0 and d["session_id"] == ses and [e["frames"] for e in d["episodes"]] == [30, 12]
    assert {s["topic"]: s["messages"] for s in d["streams"]}["/session/commits"] == 2
    code, out = run("session", "show", str(tmp_path / "s.mcap"), "--json")  # the file itself, no index
    d2 = json.loads(out)
    assert code == 0 and d2["session_id"] == ses and [e["frames"] for e in d2["episodes"]] == [30, 12]
    assert d2["episodes"][0]["outcome"] == "unknown"  # the file alone knows no outcome


def test_an_unknown_session_exits_one(tmp_path):
    Index(tmp_path / "index")
    code, out = run("session", "show", "ses_0000000000000000", "--index", str(tmp_path / "index"))
    assert code == 1 and "no session" in out


def test_list_names_every_indexed_session(tmp_path):
    ses, *_ = make(tmp_path)
    code, out = run("session", "list", "--index", str(tmp_path / "index"))
    assert code == 0 and ses in out and "sealed" in out
