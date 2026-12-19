"""B02: the LeRobot policies and trainer with the extra installed (``uv sync --extra lerobot``); skipped without it.

The slot conformance tests (tests/conformance) run lerobot_act and lerobot_diffusion too. These add what a user of
the trainer sees: an artifact the policy loads, trained on the training dataset directory with its norm, rows that
never leave the expert's action range, cameras that are read, and no artifact left behind by a failed run."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.policy import lerobot as lr
from rplat.adapters.trainer import bc
from rplat.adapters.trainer import lerobot as lt
from rplat.slots import PolicyInput, Unsupported

# a mark, not a module-level skip: every test is still collected, so CI's shard count matches collection
pytestmark = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) for m in ("lerobot", "torch")),
    reason="needs the lerobot extra: uv sync --extra lerobot",
)

JOINTS = ["a", "b", "c"]


def _dataset(tmp_path, *, action_range=1.0):
    k = np.arange(30, dtype=np.float64)
    state = np.stack([0.02 * k, -0.01 * k, 0.03 * k], axis=1)
    state = np.concatenate([state, state + 0.05])
    info = {
        "format": bc.DATASET_FORMAT,
        "version": bc.DATASET_VERSION,
        "revision_id": "ds_test",
        "revision_digest": "d" * 64,
        "norm": {
            "stats_id": "ns_test",
            "stats_digest": "e" * 64,
            "state_mean": [0.3, -0.15, 0.45],
            "state_std": [0.2, 0.1, 0.3],
            "action_std": [0.05, 0.05, 0.05],
            "action_min": [-action_range] * 3,
            "action_max": [action_range] * 3,
        },
        "arm": "follower",
        "joints": JOINTS,
        "units": "rad",
        "rate_hz": 30.0,
        "episodes": ["e0", "e1"],
        "frames": 60,
    }
    arrays = {
        "state": state,
        "action": state + 0.02,
        "episode": np.repeat(np.arange(2), 30).astype(np.int64),
        "step": np.concatenate([np.arange(30), np.arange(30)]).astype(np.int64),
        "weight": np.ones(60),
    }
    d = tmp_path / "data"
    bc.write_dataset(d, info, arrays)
    return d


def _obs(policy, fill=0.0):
    out = {}
    for p in policy.observation_spec():
        if p.kind == "language":
            continue
        shape = ((p.history,) if p.history > 1 else ()) + tuple(p.shape)
        out[p.key] = np.full(shape, fill, dtype=np.uint8 if p.kind == "image" else np.float64)
    return PolicyInput(observations=out, instruction="", time_ns=1)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lerobot")
    data = _dataset(tmp)
    out = {}
    for kind in ("act", "diffusion"):
        r = slots.create("trainer", "lerobot").train(
            {"policy": kind, "steps": 25, "batch_size": 16}, str(data), str(tmp / kind)
        )
        out[f"lerobot_{kind}"] = r
    return data, out


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_trained_artifact_loads_and_carries_the_revision_norm_and_provenance(trained, kind):
    data, results = trained
    r = results[f"lerobot_{kind}"]
    assert Path(r.artifact_path).name == lt.ARTIFACT_NAME and r.cost_usd == 0.0
    assert all(np.isfinite(v) for v in r.metrics.values()) and r.metrics["steps"] == 25.0
    p = slots.create("policy", f"lerobot_{kind}", joints=JOINTS)
    p.load(r.artifact_path)
    raw = Path(r.artifact_path).read_bytes()
    import hashlib

    assert p.artifact_sha256 == hashlib.sha256(raw).hexdigest()
    h = p.header
    info = json.loads((data / "dataset.json").read_text())
    assert h["norm"] == info["norm"] and p.norm_stats_id == "ns_test"
    assert h["meta"]["revision_id"] == "ds_test" and h["meta"]["revision_digest"] == "d" * 64
    assert h["meta"]["dataset_sha256"] == hashlib.sha256((data / "dataset.json").read_bytes()).hexdigest()
    assert h["meta"]["trainer"] == "lerobot" and h["meta"]["lerobot"] == lr.lerobot_version()
    assert lr.preflight(raw) == []
    chunk = p.infer(_obs(p, 0.3))
    assert chunk.horizon == p.horizon and len(chunk.data) == p.horizon * 3
    assert all(-1.0 <= x <= 1.0 for x in chunk.data)  # inside the expert's action range


def test_rows_never_leave_the_action_range(tmp_path):
    data = _dataset(tmp_path, action_range=0.01)
    r = slots.create("trainer", "lerobot").train({"steps": 2}, str(data), str(tmp_path / "out"))
    p = slots.create("policy", "lerobot_act", joints=JOINTS)
    p.load(r.artifact_path)
    for fill in (-5.0, 0.0, 5.0):
        assert all(-0.01 <= x <= 0.01 for x in p.infer(_obs(p, fill)).data)


def test_an_artifact_of_another_kind_is_refused(trained):
    _, results = trained
    p = slots.create("policy", "lerobot_diffusion", joints=JOINTS)
    with pytest.raises(ValueError, match="is a act policy, this adapter runs diffusion"):
        p.load(results["lerobot_act"].artifact_path)
    assert p.artifact_sha256 is None and p.model is None


def test_a_failed_run_leaves_no_artifact(tmp_path, monkeypatch):
    data = _dataset(tmp_path)

    def boom(*a, **k):
        raise FloatingPointError("training diverged at step 3: loss is not finite")

    monkeypatch.setattr(lt, "fit", boom)
    with pytest.raises(FloatingPointError, match="diverged"):
        slots.create("trainer", "lerobot").train({"steps": 5}, str(data), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists() or list((tmp_path / "out").iterdir()) == []


def test_a_dataset_whose_bytes_changed_is_refused(tmp_path):
    data = _dataset(tmp_path)
    a = np.load(data / "action.npy")
    a[0, 0] += 1.0
    np.save(data / "action.npy", a)
    with pytest.raises(ValueError, match="does not hold the bytes dataset.json records"):
        slots.create("trainer", "lerobot").train({"steps": 1}, str(data), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_finetune_is_not_offered(trained, tmp_path):
    data, results = trained
    with pytest.raises(Unsupported):
        slots.create("trainer", "lerobot").train(
            {"steps": 1}, str(data), str(tmp_path / "x"), base_artifact=results["lerobot_act"].artifact_path
        )


def test_the_job_entry_writes_result_json_or_fails_with_no_artifact(tmp_path):
    data = _dataset(tmp_path)
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"policy": "diffusion", "steps": 2}))
    bad.write_text(json.dumps({"policy": "smolvla"}))
    ok = subprocess.run(
        [sys.executable, "-c", lt.JOB_CODE, "--recipe", str(good), "--data", str(data), "--out", str(tmp_path / "ok")],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert ok.returncode == 0, ok.stderr
    body = json.loads((tmp_path / "ok" / lt.RESULT_NAME).read_text())
    assert body["artifact"] == lt.ARTIFACT_NAME and (tmp_path / "ok" / lt.ARTIFACT_NAME).exists()
    no = subprocess.run(
        [sys.executable, "-c", lt.JOB_CODE, "--recipe", str(bad), "--data", str(data), "--out", str(tmp_path / "no")],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert no.returncode == 1 and "smolvla" in no.stderr and not (tmp_path / "no").exists()


def test_training_is_repeatable_for_a_seed(tmp_path):
    data = _dataset(tmp_path)
    t = slots.create("trainer", "lerobot")
    a = t.train({"policy": "diffusion", "steps": 3, "seed": 4}, str(data), str(tmp_path / "a"))
    b = t.train({"policy": "diffusion", "steps": 3, "seed": 4}, str(data), str(tmp_path / "b"))
    ha, wa = lr.read_artifact(Path(a.artifact_path).read_bytes())
    hb, wb = lr.read_artifact(Path(b.artifact_path).read_bytes())
    assert wa == wb


def test_a_camera_is_read(tmp_path):
    cams = [{"role": "cam_front", "shape": [24, 32, 3]}]
    p = slots.create("policy", "lerobot_act", joints=JOINTS, cameras=cams, model={"vision_backbone": "resnet18"})
    p.load(None)
    keys = [(x.key, x.kind, x.shape) for x in p.observation_spec()]
    assert keys == [("follower/joint_states", "joint_state", (3,)), ("cam_front", "image", (24, 32, 3))]
    dark, bright = _obs(p, 0.0), _obs(p, 0.0)
    bright.observations["cam_front"][:] = 255
    assert p.infer(dark) != p.infer(bright)
    wrong = _obs(p, 0.0)
    wrong.observations["cam_front"] = wrong.observations["cam_front"].astype(np.float32)
    with pytest.raises(ValueError, match="must be uint8"):
        p.infer(wrong)
    path = tmp_path / "cam.rplerobot"
    p.save(str(path))
    q = slots.create("policy", "lerobot_act", joints=JOINTS, cameras=cams)
    q.load(str(path))
    assert q.infer(bright) == p.infer(bright)


def test_infer_before_load_is_refused():
    p = slots.create("policy", "lerobot_act")
    with pytest.raises(RuntimeError, match="call load first"):
        p.infer(_obs(p))
    assert p.artifact_sha256 is None


def test_untrained_default_reports_no_artifact():
    p = slots.create("policy", "lerobot_diffusion")
    p.load(None)
    assert p.artifact_sha256 is None and p.norm_stats_id is None


def _diffusion():
    p = slots.create(
        "policy",
        "lerobot_diffusion",
        joints=JOINTS,
        model={
            "horizon": 8,
            "n_action_steps": 4,
            "down_dims": [32, 32],
            "num_train_timesteps": 8,
            "num_inference_steps": 2,
        },
    )
    p.load(None)
    return p


def test_diffusion_leaves_padded_steps_out_of_the_loss():
    import torch

    p = _diffusion()
    batch = {
        "observation.state": torch.zeros(2, 2, 3),
        "observation.environment_state": torch.zeros(2, 2, 3),
        "action": torch.ones(2, 8, 3),
    }
    p.model.train()
    torch.manual_seed(0)
    kept = float(p.model.forward({**batch, "action_is_pad": torch.zeros(2, 8, dtype=torch.bool)})[0])
    torch.manual_seed(0)
    padded = float(p.model.forward({**batch, "action_is_pad": torch.ones(2, 8, dtype=torch.bool)})[0])
    assert kept > 0.0 and padded == 0.0


def test_diffusion_does_not_clamp_offsets_to_one_action_std(monkeypatch):
    import torch

    p = _diffusion()
    monkeypatch.setattr(p.model.diffusion.unet, "forward", lambda x, *a, **k: torch.full_like(x, 5.0))
    out = p.model.diffusion.generate_actions(
        {"observation.state": torch.zeros(1, 2, 3), "observation.environment_state": torch.zeros(1, 2, 3)},
        noise=torch.zeros(1, 8, 3),
    )
    assert float(out.abs().max()) > 1.0
