"""Trainer conformance: labeled cost estimates, an artifact under out_dir, finetune when declared."""

import math
from pathlib import Path

import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import CostEstimate, TrainResult, Unsupported

pytestmark = slot_targets("trainer")
RECIPE = {"steps": 1, "lr": 1e-3}


def test_estimate_is_labeled(adapter):
    est = adapter.estimate_cost(RECIPE, 1000)
    assert isinstance(est, CostEstimate) and est.basis in ("estimate", "measured") and est.usd >= 0


def test_train_writes_an_artifact_under_out_dir(adapter, tmp_path):
    data = adapter.example_dataset(tmp_path)
    out = tmp_path / "out"
    r = adapter.train(RECIPE, data, str(out))
    assert isinstance(r, TrainResult)
    art = Path(r.artifact_path)
    assert art.exists() and art.resolve().is_relative_to(out.resolve())
    assert r.metrics and all(math.isfinite(v) for v in r.metrics.values())
    assert math.isfinite(r.cost_usd) and r.cost_usd >= 0


def test_finetune_from_a_base(adapter, tmp_path):
    needs(adapter, "finetune")
    data = adapter.example_dataset(tmp_path)
    base = adapter.train(RECIPE, data, str(tmp_path / "base"))
    r = adapter.train(RECIPE, data, str(tmp_path / "tuned"), base_artifact=base.artifact_path)
    assert Path(r.artifact_path).exists()
    with pytest.raises(FileNotFoundError):
        adapter.train(RECIPE, data, str(tmp_path / "x"), base_artifact=str(tmp_path / "missing"))


def test_no_finetune_is_refused(adapter, tmp_path):
    lacks(adapter, "finetune")
    data = adapter.example_dataset(tmp_path)
    base = adapter.train(RECIPE, data, str(tmp_path / "base"))
    with pytest.raises(Unsupported):
        adapter.train(RECIPE, data, str(tmp_path / "tuned"), base_artifact=base.artifact_path)
