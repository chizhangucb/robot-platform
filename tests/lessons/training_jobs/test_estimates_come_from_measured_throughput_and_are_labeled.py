"""Lesson: an estimate says how it was made. The ledger admits the price of the whole cap; once runs of the same
command finished, the expected cost comes from their measured time and is labelled measured."""

from b14_kit import cloud, home, ledger_rows, run


def test_the_first_run_is_a_labelled_guess_and_later_runs_are_measured(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    first = run(p, fc, cmd=["sleep", "0.3"])
    assert first.state == "succeeded" and first.expected is None
    assert "no measured runs of this command yet" in ledger_rows(p)[0]["basis"]
    second = run(p, fc, cmd=["sleep", "0.3"])
    m = second.expected
    assert m is not None and m.runs == 1 and 0.3 <= m.longest_s < 60
    assert m.detail.startswith("measured:") and m.to_dict()["basis"] == "measured"
    basis = ledger_rows(p)[2]["basis"]
    assert basis.startswith("estimate: at most") and "expected" in basis and "measured" in basis
    other = run(p, fc, cmd=["sleep", "0.1"])
    assert other.expected is None, "another command has no measurements of its own"
