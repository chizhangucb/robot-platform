"""Lesson "preflight before spend": fail on silent fallback init (PLAN.md section 6), for the LeRobot policies.

LeRobot's own ``from_pretrained`` loads weights with ``strict=False``: a tensor missing from the file keeps the
model's random init and only a log line says so. The first test shows that hazard on LeRobot itself; the rest show
that rplat's ``preflight`` and ``load`` refuse every such artifact, naming the tensors, and never hold a half
loaded model."""

import importlib.util

import pytest

from rplat import slots
from rplat.adapters.policy import lerobot as lr

HAS_EXTRA = all(importlib.util.find_spec(m) for m in ("lerobot", "torch"))
# a mark, not a module-level skip: every test is still collected, so CI's shard count matches collection
pytestmark = pytest.mark.skipif(not HAS_EXTRA, reason="needs the lerobot extra: uv sync --extra lerobot")
if HAS_EXTRA:
    import torch
    from safetensors.torch import load as st_load
    from safetensors.torch import save as st_save

DROPPED = "model.action_head.weight"


def _saved(kind="act"):
    p = slots.create("policy", f"lerobot_{kind}")
    p.load(None)
    return p, p.to_bytes()


def _with_weights(data, change):
    h, w = lr.read_artifact(data)
    tensors = dict(st_load(w))
    change(tensors)
    return lr.pack({k: v for k, v in h.items() if k != "weights"}, st_save(tensors))


def test_lerobots_own_loader_keeps_a_missing_tensor_at_its_random_init(tmp_path):
    from lerobot.policies.act.modeling_act import ACTPolicy

    p, _ = _saved()
    p.model.save_pretrained(tmp_path / "ckpt")
    f = tmp_path / "ckpt" / "model.safetensors"
    tensors = dict(st_load(f.read_bytes()))
    saved = tensors.pop(DROPPED)
    f.write_bytes(st_save(tensors))
    torch.manual_seed(123)  # another init than the one saved
    loaded = ACTPolicy.from_pretrained(tmp_path / "ckpt")  # no error: strict=False
    assert not torch.equal(loaded.state_dict()[DROPPED], saved)  # silently a random tensor


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda t: t.pop(DROPPED), "missing from the weights, so they would keep their random init"),
        (lambda t: t.update(extra=torch.zeros(2)), "the model does not have"),
        (lambda t: t.update({DROPPED: torch.zeros(3, 3)}), f"tensor {DROPPED} is \\(3, 3\\)"),
        (lambda t: t.update({DROPPED: t[DROPPED].double()}), "torch.float64"),
        (lambda t: t[DROPPED].fill_(float("nan")), "holds NaN or infinity"),
    ],
)
def test_preflight_and_load_refuse_weights_that_do_not_cover_the_model(change, why):
    p, data = _saved()
    bad = _with_weights(data, change)
    problems = lr.preflight(bad)
    assert problems and any(__import__("re").search(why, x) for x in problems), problems
    fresh = slots.create("policy", "lerobot_act")
    with pytest.raises(ValueError, match=why):
        fresh.load_bytes(bad)
    assert fresh.model is None and fresh.artifact_sha256 is None  # nothing half loaded


def test_a_good_artifact_passes_preflight_and_every_tensor_comes_from_the_file():
    p, data = _saved("diffusion")
    assert lr.preflight(data) == []
    q = slots.create("policy", "lerobot_diffusion")
    torch.manual_seed(999)
    q.load_bytes(data)
    for k, v in p.model.state_dict().items():
        assert torch.equal(q.model.state_dict()[k], v), k


def test_preflight_names_an_artifact_that_is_not_one():
    assert lr.preflight(b"not an artifact") == [f"not a {lr.FORMAT} artifact (bad magic)"]


def test_no_backbone_is_fetched_at_build():
    p, _ = _saved()
    assert p.model.config.pretrained_backbone_weights is None
    d, _ = _saved("diffusion")
    assert d.model.config.pretrained_backbone_weights is None


def test_preflight_names_a_model_that_cannot_be_built(monkeypatch):
    _, data = _saved()

    def broken(header, **kw):
        raise OSError("no such backbone")

    monkeypatch.setattr(lr, "build_model", broken)
    assert lr.preflight(data) == ["the act model cannot be built: OSError: no such backbone"]
