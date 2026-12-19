"""B02: the LeRobot adapters without the extra. Discovery and doctor list them with what they need, their conformance
skips naming it, and everything that needs no torch (settings, headers, targets) is checked here, in CI."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.policy import lerobot as lr
from rplat.adapters.trainer import lerobot as lt

ADAPTERS = {"policy": ("lerobot_act", "lerobot_diffusion", "lerobot_smolvla"), "trainer": ("lerobot",)}

BLOCKED = r"""
import importlib.abc, json, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"lerobot", "torch", "transformers", "diffusers"}:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None
sys.meta_path.insert(0, Block())
from rplat.cli.doctor import build_report
r = build_report()
print(json.dumps({"report": r, "loaded": sorted(m for m in ("torch", "lerobot") if m in sys.modules)}))
"""


def _doctor_without_extra():
    p = subprocess.run([sys.executable, "-c", BLOCKED], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_doctor_shows_each_lerobot_adapter_and_what_it_needs_when_the_extra_is_absent():
    out = _doctor_without_extra()
    assert out["loaded"] == []  # discovery imported no vendor SDK
    rows = {(s["slot"], a["name"]): a for s in out["report"]["slots"] for a in s["adapters"]}
    for slot, names in ADAPTERS.items():
        for name in names:
            a = rows[(slot, name)]
            assert a["available"] is False and a["reason"] == "missing package lerobot", a
    missing = {m["name"]: m for m in out["report"]["missing"]}
    assert missing["policy:lerobot_act"]["blocks"] == ["the LeRobot ACT policy"]
    assert missing["policy:lerobot_diffusion"]["blocks"] == ["the LeRobot Diffusion policy"]
    assert missing["policy:lerobot_smolvla"]["blocks"] == ["the LeRobot SmolVLA policy (vision, language, action)"]
    assert missing["trainer:lerobot"]["blocks"] == ["LeRobot training (ACT, Diffusion)"]


def test_conformance_skips_naming_the_missing_package(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name.split(".")[0] in ("lerobot", "torch") else real(name, *a),
    )
    for slot, names in ADAPTERS.items():
        for name in names:
            assert slots.get(slot, name).available() == (False, "missing package lerobot")


def test_discovery_registers_them_without_importing_torch():
    code = (
        "import sys; from rplat import slots; slots.adapters('policy'); slots.adapters('trainer'); "
        "print(sorted(m for m in ('torch', 'lerobot', 'transformers') if m in sys.modules))"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"
    for slot, names in ADAPTERS.items():
        assert set(names) <= set(slots.adapters(slot))


def test_smolvla_needs_its_backbone_in_the_local_cache():
    pytest.importorskip("huggingface_hub")
    why = lr.backbone_missing("HuggingFaceTB/does-not-exist")
    assert "local Hugging Face cache" in why and "model.safetensors" in why


# ---------------------------------------------------------------- settings and recipes, refused by name


@pytest.mark.parametrize(
    "kind, model, why",
    [
        ("act", {"bogus": 1}, "unknown act model setting"),
        ("act", {"dim_model": 130, "n_heads": 4}, "multiple of n_heads"),
        ("act", {"chunk_size": 0}, "chunk_size must be a whole number"),
        ("act", {"chunk_size": True}, "chunk_size must be a whole number"),
        ("act", {"dropout": float("nan")}, "dropout must be a finite number"),
        ("act", {"use_vae": 1}, "use_vae must be one of"),
        ("act", {"vision_backbone": "resnet50"}, "vision_backbone must be one of"),
        ("diffusion", {"horizon": 10}, "multiple of 2 \\*\\* len"),
        ("diffusion", {"n_action_steps": 16}, "n_action_steps must be at most"),
        ("diffusion", {"down_dims": []}, "down_dims"),
        ("diffusion", {"num_inference_steps": 200}, "num_inference_steps"),
        ("smolvla", {"vlm_model_name": "someone/else"}, "vlm_model_name must be one of"),
        ("pi0", {}, "unknown LeRobot policy kind"),
    ],
)
def test_model_settings_are_checked(kind, model, why):
    with pytest.raises(ValueError, match=why):
        lr.check_model(kind, model)


def test_model_defaults_fill_what_is_left_out():
    m = lr.check_model("diffusion", {"horizon": 8, "n_action_steps": 4})
    assert m["horizon"] == 8 and m["n_obs_steps"] == 2 and lr.rows_per_call("diffusion", m) == 4
    assert lr.obs_steps("diffusion", m) == 2 and lr.obs_steps("act", lr.check_model("act", None)) == 1


@pytest.mark.parametrize(
    "recipe, why",
    [
        ({"policy": "smolvla"}, "training dataset holds joint states and actions only"),
        ({"policy": "pi0"}, "policy must be one of"),
        ({"steps": 0}, "steps must be a whole number"),
        ({"lr": 0}, "lr must be a finite number > 0"),
        ({"lr": float("inf")}, "lr must be a finite number"),
        ({"threads": 1000}, "threads must be at most"),
        ({"hidden": [8]}, "unknown recipe key"),
        ({"model": {"nope": 1}}, "unknown act model setting"),
    ],
)
def test_recipes_are_checked(recipe, why):
    with pytest.raises(ValueError, match=why):
        lt.check_recipe(recipe)


def test_the_estimate_is_free_and_labeled():
    est = lt.LeRobotTrainer().estimate_cost({"policy": "diffusion"}, 1000)
    assert est.usd == 0.0 and est.basis == "estimate"


# ---------------------------------------------------------------- the artifact header


def _header(**over):
    h = {
        "format": lr.FORMAT,
        "version": lr.FORMAT_VERSION,
        "kind": "act",
        "arm": "follower",
        "joints": ["a", "b"],
        "units": "rad",
        "cameras": [],
        "dt": 1 / 30,
        "model": lr.check_model("act", None),
        "seed": 0,
        "norm": {
            "stats_id": None,
            "stats_digest": None,
            "state_mean": [0.0, 0.0],
            "state_std": [1.0, 1.0],
            "action_std": [1.0, 1.0],
            "action_min": [-1.0, -1.0],
            "action_max": [1.0, 1.0],
        },
        "weights": {"sha256": "0" * 64, "bytes": 1},
        "meta": {},
    }
    h.update(over)
    return h


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda h: h.pop("seed"), "missing keys \\['seed'\\]"),
        (lambda h: h.update(extra=1), "unknown keys \\['extra'\\]"),
        (lambda h: h.update(kind="pi0"), "unknown kind"),
        (lambda h: h.update(joints=["a", "a"]), "each joint once"),
        (lambda h: h["model"].pop("chunk_size"), "model must state every act setting"),
        (lambda h: h["model"].update(chunk_size=-1), "chunk_size must be a whole number"),
        (lambda h: h["norm"].update(state_std=[1.0, 0.0]), "norm.state_std holds a value <= 0"),
        (lambda h: h["norm"].update(action_min=[2.0, 0.0]), "action_min is above"),
        (lambda h: h["norm"].update(stats_id="ns_1"), "both set or both null"),
        (lambda h: h.update(cameras=[{"role": "cam", "shape": [4, 4, 1]}]), "shape must be"),
        (lambda h: h.update(cameras=[{"role": "follower", "shape": [4, 4, 3]}]), "cannot be the arm"),
        (lambda h: h.update(kind="smolvla", model=lr.check_model("smolvla", None)), "at least one camera"),
        (lambda h: h.update(dt=float("nan")), "dt must be"),
        (lambda h: h.update(weights={"sha256": "x", "bytes": 1}), "weights must be"),
    ],
)
def test_a_bad_header_is_refused(change, why):
    h = _header()
    change(h)
    with pytest.raises(ValueError, match=why):
        lr.check_header(h)


def test_artifact_bytes_round_trip_and_tampering_is_refused():
    data = lr.pack(_header(), b"weights")
    h, w = lr.read_artifact(data)
    assert w == b"weights" and h["weights"]["bytes"] == 7
    with pytest.raises(ValueError, match="bad magic"):
        lr.read_artifact(b"X" + data[1:])
    with pytest.raises(ValueError, match="sha256"):
        lr.read_artifact(data[:-1] + b"X")
    with pytest.raises(ValueError, match="weight bytes"):
        lr.read_artifact(data + b"!")
    with pytest.raises(ValueError, match="header length"):
        lr.read_artifact(data[:8] + struct.pack("<Q", 1 << 40) + data[16:])


# ---------------------------------------------------------------- training targets


def _arrays():
    # episode 0: steps 0, 1, 3 (step 2 was taken out of the view); episode 1: steps 5, 6
    return {
        "episode": np.array([0, 0, 0, 1, 1]),
        "step": np.array([0, 1, 3, 5, 6]),
        "action": np.array([[0.0], [1.0], [3.0], [50.0], [60.0]]),
        "state": np.array([[0.5], [1.5], [3.5], [55.0], [65.0]]),
    }


def test_targets_bridge_gaps_pad_past_the_end_and_never_cross_episodes():
    vals, pad = lt.at_offsets(_arrays(), "action", range(3))
    assert vals[:, :, 0].tolist() == [[0, 1, 1], [1, 1, 3], [3, 3, 3], [50, 60, 60], [60, 60, 60]]
    assert pad.tolist() == [
        [False, False, False],
        [False, False, False],
        [False, True, True],
        [False, False, True],
        [False, True, True],
    ]


def test_history_before_the_first_step_takes_the_first_value():
    vals, pad = lt.at_offsets(_arrays(), "state", range(-1, 1))
    assert vals[:, :, 0].tolist() == [[0.5, 0.5], [0.5, 1.5], [1.5, 3.5], [55, 55], [55, 65]]
    assert not pad.any()


def test_an_episode_that_repeats_a_step_is_refused():
    a = _arrays()
    a["step"] = np.array([0, 1, 1, 5, 6])
    with pytest.raises(ValueError, match="repeats a control step"):
        lt.at_offsets(a, "action", range(2))


@pytest.mark.parametrize(
    "name, values", [("step", [0.0, float("nan")]), ("step", [0.0, 1.5]), ("episode", [0.0, float("nan")])]
)
def test_a_step_or_episode_that_is_not_a_whole_number_is_refused(name, values):
    a = {"episode": np.array([0, 0]), "step": np.array([0, 1]), "action": np.ones((2, 1)), "state": np.zeros((2, 1))}
    a[name] = np.array(values)
    with pytest.raises(ValueError, match=f"{name} must hold whole numbers"):
        lt.at_offsets(a, "action", range(2))


def test_a_job_that_fails_after_training_leaves_no_artifact_and_no_result(tmp_path, monkeypatch, capsys):
    from rplat.slots import TrainResult

    def fake_train(self, recipe, dataset_dir, out_dir, base_artifact=None):
        art = Path(out_dir) / lt.ARTIFACT_NAME
        art.parent.mkdir(parents=True, exist_ok=True)
        art.write_bytes(b"trained")
        return TrainResult(str(art), {"loss": 0.1}, 0.0, "trained")

    real_replace = lt.os.replace

    def failing_replace(src, dst):
        if Path(dst).name == lt.RESULT_NAME:
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(lt.LeRobotTrainer, "train", fake_train)
    monkeypatch.setattr(lt.os, "replace", failing_replace)
    (tmp_path / "r.json").write_text("{}")
    rc = lt.main(["--recipe", str(tmp_path / "r.json"), "--data", str(tmp_path), "--out", str(tmp_path / "out")])
    assert rc == 1 and "disk full" in capsys.readouterr().err
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == []
