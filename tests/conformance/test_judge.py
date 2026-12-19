"""Judge conformance: outcomes from the vocabulary, the examples judged right, no guess without evidence."""

from harness import lacks, needs, slot_targets

from rplat.schema.vocab import JUDGE_KINDS, OUTCOMES
from rplat.slots import Evidence, Verdict

pytestmark = slot_targets("judge")


def test_kind_is_known(adapter):
    assert adapter.KIND in JUDGE_KINDS


def test_examples_are_judged_as_stated(adapter):
    examples = adapter.example_evidence()
    assert examples
    for ev, want in examples:
        v = adapter.judge(ev)
        assert isinstance(v, Verdict) and v.outcome in OUTCOMES and v.reason
        assert v.outcome == want, (ev, v)


def test_no_evidence_is_unknown(adapter):
    v = adapter.judge(Evidence("ep_0000000000000009", "ball_into_tray"))
    assert v.outcome == "unknown" and v.reason


def test_confidence(adapter):
    needs(adapter, "confidence")
    for ev, _ in adapter.example_evidence():
        c = adapter.judge(ev).confidence
        assert c is not None and 0.0 <= c <= 1.0


def test_no_confidence_claimed_without_the_capability(adapter):
    lacks(adapter, "confidence")
    assert all(adapter.judge(ev).confidence is None for ev, _ in adapter.example_evidence())
