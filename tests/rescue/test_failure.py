"""The failure judge: the trivial detector always runs, a learned judge only beside it; agreement gives the tag and
the cause, disagreement or no evidence gives unknown and needs_review; the labels land in the index for committed
episodes only and read back through the normal reader."""

import pytest

from rplat.rescue.failure import FAILURE_TAGS, FailureJudge
from rplat.slots import Judge, Verdict

EP = "ep_0000000000000001"


class Learned(Judge):
    """A stand-in learned judge: says what it is told. Not registered."""

    KIND = "model"
    ADAPTER_NAME = "learned"

    def __init__(self, outcome="success", boom=False):
        self.outcome, self.boom = outcome, boom

    def example_evidence(self):
        return []

    def judge(self, evidence):
        if self.boom:
            raise RuntimeError("model server down")
        return Verdict(self.outcome, f"the model says {self.outcome}", 0.7)


@pytest.mark.parametrize(
    "facts, outcome, tag",
    [
        ({"end_reason": "finished", "in_tray": True, "alerts": []}, "success", None),
        ({"end_reason": "finished", "in_tray": True, "alerts": ["drift"]}, "success", None),
        ({"end_reason": "finished", "in_tray": False, "alerts": ["stuck"]}, "failure", "stuck"),
        ({"end_reason": "finished", "in_tray": False, "alerts": ["failing", "drift"]}, "failure", "failing"),
        ({"end_reason": "finished", "in_tray": False, "alerts": ["drift"]}, "failure", "missed"),
        ({"end_reason": "stop_latch", "alerts": ["stuck"]}, "failure", "stopped"),
        ({"end_reason": "aborted", "alerts": []}, "failure", "aborted"),
        ({"end_reason": "finished", "alerts": []}, "unknown", "needs_review"),
        ({"end_reason": "finished", "in_tray": "yes", "alerts": []}, "unknown", "needs_review"),
        ({"end_reason": None, "in_tray": True}, "unknown", "needs_review"),
        ({"end_reason": "finished", "in_tray": True, "alerts": "stuck"}, "unknown", "needs_review"),
        ({"end_reason": "finished", "in_tray": True}, "unknown", "needs_review"),  # monitors not reported: unknown
        ({"end_reason": "stop_latch"}, "unknown", "needs_review"),
    ],
)
def test_the_trivial_detector_gives_the_outcome_tag_and_cause(facts, outcome, tag):
    lab = FailureJudge().label(EP, "ball_into_tray", facts)
    assert (lab.outcome, lab.tag) == (outcome, tag)
    assert lab.cause and set(lab.verdicts) == {"rule"}
    assert tag is None or tag in FAILURE_TAGS


def test_a_learned_judge_runs_beside_the_trivial_detector_never_in_its_place():
    fj = FailureJudge([Learned("failure")])
    agree = fj.label(EP, "t", {"end_reason": "finished", "in_tray": False, "alerts": []})
    assert (agree.outcome, agree.tag) == ("failure", "missed") and set(agree.verdicts) == {"rule", "learned"}
    off = fj.label(EP, "t", {"end_reason": "finished", "in_tray": True, "alerts": []})
    assert (off.outcome, off.tag) == ("unknown", "needs_review")
    assert "disagree" in off.cause and "learned says failure" in off.cause
    down = FailureJudge([Learned(boom=True)]).label(EP, "t", {"end_reason": "finished", "in_tray": True, "alerts": []})
    assert (down.outcome, down.tag) == ("unknown", "needs_review") and "model server down" in down.cause


def test_the_trivial_detector_must_be_a_rule_judge():
    with pytest.raises(ValueError, match="rule judge"):
        FailureJudge(trivial=Learned())


class Flaky:
    """An index whose writes fail from the ``fail_at``-th one on; keeps what landed."""

    def __init__(self, fail_at):
        self.fail_at, self.rows = fail_at, []

    def label_committed(self, ep, key, value):
        if len(self.rows) >= self.fail_at:
            raise RuntimeError("index lock lost")
        self.rows.append((ep, key, value))


def test_a_label_write_that_fails_part_way_says_what_landed_and_flags_review_first():
    from rplat.rescue.failure import LabelWriteError, record_label

    lab = FailureJudge().label(EP, "t", {"end_reason": "finished", "in_tray": "?", "alerts": ["stuck"]})
    assert lab.tag == "needs_review"
    idx = Flaky(fail_at=1)
    with pytest.raises(LabelWriteError) as e:
        record_label(idx, lab, rescued=True)
    assert idx.rows == [(EP, "validity_flag", "needs_review")]  # the review flag lands before anything else
    assert e.value.written == ["validity_flag=needs_review"] and "index lock lost" in str(e.value)
