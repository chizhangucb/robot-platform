"""Lesson (PLAN.md section 6, baselines): a trivial detector runs beside any learned one. The failure judge always
runs the rule judge, a learned judge's verdict only counts when the trivial detector agrees, and a learned judge
cannot take the trivial detector's seat."""
import pytest

from rplat import slots
from rplat.rescue.failure import FailureJudge
from rplat.slots import Judge, Verdict


class Learned(Judge):
    KIND = "model"
    ADAPTER_NAME = "learned"

    def example_evidence(self):
        return []

    def judge(self, evidence):
        return Verdict("success", "looks done to the model", 0.9)


def test_every_label_carries_the_trivial_detectors_verdict():
    lab = FailureJudge([Learned()]).label("ep_0000000000000001", "ball_into_tray",
                                          {"end_reason": "finished", "in_tray": True, "alerts": []})
    assert lab.verdicts["rule"]["outcome"] == "success" and lab.verdicts["learned"]["outcome"] == "success"


def test_a_learned_verdict_the_trivial_detector_contradicts_goes_to_a_person():
    lab = FailureJudge([Learned()]).label("ep_0000000000000001", "ball_into_tray",
                                          {"end_reason": "finished", "in_tray": False, "alerts": ["stuck"]})
    assert lab.outcome == "unknown" and lab.tag == "needs_review"


def test_the_trivial_detector_is_the_registered_rule_judge_and_cannot_be_swapped_out():
    assert type(FailureJudge().trivial) is type(slots.create("judge", "rule"))
    with pytest.raises(ValueError):
        FailureJudge(trivial=Learned())
