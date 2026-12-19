"""Lesson: checkpoints are mirrored during the job, and a job whose machine is lost resumes from the mirror by
default, ending where an uninterrupted job ends."""

from b14_kit import WS, cloud, drop_first, final, home, ledger_rows, run, uninterrupted

from rplat.improve import jobs


def test_a_dropped_job_resumes_from_the_mirror_and_ends_where_it_would_have(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(3))
    assert r.state == "succeeded"
    a1, a2 = r.attempts
    assert a1.dropped and a1.state == "failed" and "lost" in a1.detail
    assert a2.state == "succeeded" and a2.resumed_from, "attempt 2 started from the mirror"
    j = jobs.journal(p.meta, WS, r.run_id)
    resumed = j.of("attempt")[1]["resumed_from"]
    mirrored_by_1 = {name for e in j.of("mirror") if e["attempt"] == 1 for name in e["files"]}
    assert set(resumed) <= mirrored_by_1, "it resumed only from files mirrored while attempt 1 ran"
    got = final(p, r)
    assert got["resumed_from"] > 0
    want = uninterrupted()
    assert abs(got["w"] - want["w"]) < 1e-12 and abs(got["b"] - want["b"]) < 1e-12
    kinds = [(x["kind"], x["resource"].split(" of ")[0]) for x in ledger_rows(p)]
    assert kinds == [
        ("estimate", "target gpu attempt 1"),
        ("actual", "target gpu attempt 1"),
        ("estimate", "target gpu attempt 2"),
        ("actual", "target gpu attempt 2"),
    ]
    assert not [x for x in fc.resources() if x.billing], "nothing left running"


def test_a_command_that_fails_is_not_paid_for_again(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, cmd=["false"])
    assert r.state == "failed" and len(r.attempts) == 1 and not r.attempts[0].dropped
