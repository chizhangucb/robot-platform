"""C04 upper rungs, the trainers alone: what each frame weighs or is fit to, exact base folds, labeled datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.policy.bc_mlp import BcMlpPolicy, forward, init_weights, read_artifact
from rplat.adapters.trainer import _upper, bc, dagger_weighted, distill, recap_lite, residual_rl
from rplat.slots import PolicyInput

UPPER = ("dagger_weighted", "recap_lite", "residual_rl", "distill")
SMALL = {"steps": 30, "batch_size": 16, "hidden": [8, 8], "seed": 2, "value_steps": 20}


def small(name: str) -> dict:
    return {k: v for k, v in SMALL.items() if k != "value_steps" or name in ("recap_lite", "residual_rl")}


def labeled(tmp_path: Path, **edit) -> tuple[str, dict, dict]:
    d = _upper.example_labeled_dataset(tmp_path, "t")
    info, arrays = bc.read_dataset(d)
    if edit:
        import shutil

        shutil.rmtree(d)
        arrays = {**arrays, **{k: v for k, v in edit.items() if k in arrays}}
        info = {k: v for k, v in info.items() if k != "arrays"} | {k: v for k, v in edit.items() if k not in arrays}
        bc.write_dataset(d, info, arrays)
        info, arrays = bc.read_dataset(d)  # what a trainer reads, checked
    return d, info, arrays


# ---------------------------------------------------------------- the labeled dataset


def test_bc_still_reads_an_unlabeled_dataset_and_a_rung_that_weighs_by_labels_refuses_it(tmp_path):
    d = slots.create("trainer", "bc").example_dataset(tmp_path)
    info, arrays = bc.read_dataset(d)
    assert info["version"] == bc.DATASET_VERSION and "source" not in arrays
    assert Path(slots.create("trainer", "distill").train({"steps": 2}, d, str(tmp_path / "s")).artifact_path).exists()
    for name in ("dagger_weighted", "recap_lite", "residual_rl"):
        with pytest.raises(ValueError, match="no .* labels"):
            slots.create("trainer", name).train(small(name), d, str(tmp_path / name))
        assert not (tmp_path / name / bc.ARTIFACT_NAME).exists()


def test_bc_trains_on_a_labeled_dataset_and_ignores_the_labels(tmp_path):
    d, _, _ = labeled(tmp_path)
    assert Path(slots.create("trainer", "bc").train({"steps": 3}, d, str(tmp_path / "o")).artifact_path).exists()


@pytest.mark.parametrize(
    "edit, why",
    [
        ({"source": np.full(60, 9, dtype=np.int64)}, "outside its word list"),
        ({"phase": np.full(60, -1, dtype=np.int64)}, "outside its word list"),
        ({"outcome": np.r_[np.zeros(59, dtype=np.int64), [1]]}, "more than one outcome"),
        ({"source": np.zeros(60)}, "whole number"),
    ],
)
def test_a_bad_label_array_is_refused_by_name(tmp_path, edit, why):
    with pytest.raises(ValueError, match=why):
        labeled(tmp_path, **edit)


def test_label_words_are_checked_not_trusted(tmp_path):
    d, _, _ = labeled(tmp_path)
    f = Path(d) / "dataset.json"
    body = json.loads(f.read_text())
    body["labels"] = {**body["labels"], "outcome": ["failure", "success", "unknown"]}  # swapped meaning
    f.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="labels must be exactly"):
        bc.read_dataset(d)


@pytest.mark.parametrize("version", [3, True, "2", None])
def test_an_unknown_dataset_version_is_refused(tmp_path, version):
    d, _, _ = labeled(tmp_path)
    f = Path(d) / "dataset.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "version": version}))
    with pytest.raises(ValueError):
        bc.read_dataset(d)


def test_the_dataset_digest_is_of_the_bytes_parsed(tmp_path):
    import hashlib

    d, _, _ = labeled(tmp_path)
    _, _, sha = bc.load_dataset(d)
    assert sha == hashlib.sha256((Path(d) / "dataset.json").read_bytes()).hexdigest()


# ---------------------------------------------------------------- every upper rung


@pytest.mark.parametrize("name", UPPER)
def test_same_seed_and_data_give_the_same_bytes(tmp_path, name):
    t = slots.create("trainer", name)
    d = t.example_dataset(tmp_path)
    a = Path(t.train(small(name), d, str(tmp_path / "a")).artifact_path).read_bytes()
    b = Path(t.train(small(name), d, str(tmp_path / "b")).artifact_path).read_bytes()
    c = Path(t.train({**small(name), "seed": 3}, d, str(tmp_path / "c")).artifact_path).read_bytes()
    assert a == b != c
    h, _ = read_artifact(a)
    assert h["meta"]["trainer"] == name and h["meta"]["base_artifact_sha256"] is None


@pytest.mark.parametrize(
    "name, recipe, why",
    [
        ("dagger_weighted", {"correction_weight": 0.5}, "correction_weight"),
        ("dagger_weighted", {"policy_weight": float("nan")}, "policy_weight"),
        ("dagger_weighted", {"pre_takeover_steps": -1}, "pre_takeover_steps"),
        ("recap_lite", {"beta": 0}, "beta"),
        ("recap_lite", {"gamma": 1.5}, "gamma"),
        ("recap_lite", {"value_hidden": []}, "value_hidden"),
        ("residual_rl", {"max_weight": True}, "max_weight"),
        ("distill", {"teacher_weight": 2}, "teacher_weight"),
        ("distill", {"gamma": 0.9}, "unknown recipe key"),
        ("recap_lite", {"stpes": 1}, "unknown recipe key"),
    ],
)
def test_a_bad_recipe_is_refused_by_name(tmp_path, name, recipe, why):
    t = slots.create("trainer", name)
    with pytest.raises(ValueError, match=why):
        t.train(recipe, t.example_dataset(tmp_path), str(tmp_path / "out"))
    assert not (tmp_path / "out" / bc.ARTIFACT_NAME).exists()


@pytest.mark.parametrize("name", UPPER)
def test_the_job_entry_point_reports_by_exit_status(tmp_path, name, capsys):
    mod = {
        "dagger_weighted": dagger_weighted,
        "recap_lite": recap_lite,
        "residual_rl": residual_rl,
        "distill": distill,
    }[name]
    d = slots.create("trainer", name).example_dataset(tmp_path)
    rf = tmp_path / "r.json"
    rf.write_text(json.dumps(small(name)))
    assert mod.main(["--recipe", str(rf), "--data", d, "--out", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / bc.RESULT_NAME).read_text())["artifact"] == bc.ARTIFACT_NAME
    rf.write_text(json.dumps({"steps": 0}))
    assert mod.main(["--recipe", str(rf), "--data", d, "--out", str(tmp_path / "bad")]) == 1
    assert "steps" in capsys.readouterr().err and not (tmp_path / "bad" / bc.ARTIFACT_NAME).exists()
    assert f"from rplat.adapters.trainer.{name} import main" in mod.JOB_CODE


# ---------------------------------------------------------------- dagger weighted


def test_dagger_weights_corrections_up_policy_down_and_drops_the_mistakes_before_a_takeover(tmp_path):
    _, info, arrays = labeled(tmp_path)
    r = dagger_weighted.check_recipe({"correction_weight": 4.0, "policy_weight": 0.5, "pre_takeover_steps": 3})
    w, counts = dagger_weighted.frame_weights(info, arrays, r)
    raw = w  # mean 1: compare ratios
    demo, corr = raw[0], raw[29]  # episode 0 is a teleop demo; step 9 of episode 1 is correcting
    assert corr / demo == pytest.approx(4.0)
    assert raw[20] / demo == pytest.approx(0.5)  # episode 1 step 0: the policy, far from the takeover
    assert np.all(raw[25:28] == 0) and raw[24] > 0  # the 3 policy steps before the takeover at step 8
    assert raw[35] / demo == pytest.approx(1.0)  # handback (a person, handing back)
    assert raw[45] / demo == pytest.approx(0.5)  # a policy episode with no takeover keeps its policy weight
    assert counts == {"correction_frames": 7.0, "policy_frames": 32.0, "dropped_before_takeover": 3.0}
    assert w.mean() == pytest.approx(1.0)


def test_dagger_refuses_a_dataset_where_every_frame_weighs_zero(tmp_path):
    _, info, arrays = labeled(tmp_path)
    src = np.full(60, bc.LABELS["source"].index("policy"), dtype=np.int64)
    r = dagger_weighted.check_recipe({"policy_weight": 0.0})
    with pytest.raises(ValueError, match="every frame weighs zero"):
        dagger_weighted.frame_weights(info, {**arrays, "source": src}, r)


# ---------------------------------------------------------------- the advantage


def test_recap_refuses_an_episode_with_no_known_outcome(tmp_path):
    out = np.r_[np.zeros(40, dtype=np.int64), np.full(20, bc.LABELS["outcome"].index("unknown"), dtype=np.int64)]
    d, _, _ = labeled(tmp_path, outcome=out)
    for name in ("recap_lite", "residual_rl"):
        with pytest.raises(ValueError, match=r"\['e2'\] have no known outcome"):
            slots.create("trainer", name).train(small(name), d, str(tmp_path / name))
        assert not (tmp_path / name / bc.ARTIFACT_NAME).exists()


def test_a_failed_episode_weighs_less_than_a_success(tmp_path):
    _, info, arrays = labeled(tmp_path)
    r = recap_lite.check_recipe({"value_steps": 300, "seed": 1})
    x, _, _ = bc.inputs_and_targets(info, arrays, r["horizon"])
    w, m = _upper.advantage_weights(info, arrays, x, np.ones(60), r)
    assert w[40:].mean() < w[:40].mean()
    assert m["success_episodes"] == 2 and m["failure_episodes"] == 1 and 0 < m["effective_frames"] <= 60
    assert w.mean() == pytest.approx(1.0) and w.min() > 0


# ---------------------------------------------------------------- base artifacts: residual and distill


def _base(tmp_path: Path, d: str, hidden=(8, 8), name="bc", **over) -> str:
    t = slots.create("trainer", name)
    return t.train(
        {"steps": 40, "batch_size": 16, "hidden": list(hidden), "seed": 9, **over},
        d,
        str(tmp_path / f"base-{name}-{len(hidden)}"),
    ).artifact_path


def _rows(path: str, state: np.ndarray) -> np.ndarray:
    p = BcMlpPolicy()
    p.load(path)
    return np.asarray(p.infer(PolicyInput(observations={p.state_key: state})).data).reshape(p.horizon, -1)


def test_fold_norm_is_exact():
    rng = np.random.default_rng(0)
    n, H = 3, 4
    arrays = init_weights([n, 5, 5, H * n], 1)
    header = {
        "horizon": H,
        "norm": {"state_mean": [0.1, -0.2, 0.3], "state_std": [0.5, 2.0, 1.5], "action_std": [0.3, 0.7, 1.1]},
    }
    new = {"state_mean": [0.0, 0.4, -0.1], "state_std": [1.2, 0.9, 0.4], "action_std": [0.2, 1.3, 0.6]}
    s = rng.normal(size=(7, n))
    hn = header["norm"]
    old_abs = (
        s[:, None, :] + forward(arrays, (s - hn["state_mean"]) / hn["state_std"]).reshape(7, H, n) * hn["action_std"]
    )
    folded = _upper.fold_norm(header, arrays, new)
    new_abs = (
        s[:, None, :] + forward(folded, (s - new["state_mean"]) / new["state_std"]).reshape(7, H, n) * new["action_std"]
    )
    assert np.allclose(old_abs, new_abs, atol=1e-12)


def test_merge_is_the_sum_of_base_and_head_exactly():
    x = np.random.default_rng(1).normal(size=(5, 3))
    base, head = init_weights([3, 6, 4, 8], 2), init_weights([3, 2, 5, 8], 3)
    merged = _upper.merge(base, head)
    assert np.allclose(forward(merged, x), forward(base, x) + forward(head, x), atol=1e-12)
    assert [a.shape for a in merged[::2]] == [(3, 8), (8, 9), (9, 8)]
    with pytest.raises(ValueError, match="same depth|base's depth"):
        _upper.merge(base, init_weights([3, 2, 8], 3))


def test_residual_starts_from_the_base_and_names_it(tmp_path):
    import hashlib

    d, info, arrays = labeled(tmp_path)
    base = _base(tmp_path, d)
    t = slots.create("trainer", "residual_rl")
    res = t.train(
        {**small("residual_rl"), "hidden": [4, 4], "lr": 1e-9, "steps": 1}, d, str(tmp_path / "r"), base_artifact=base
    )
    h, _ = read_artifact(Path(res.artifact_path).read_bytes())
    assert h["meta"]["base_artifact_sha256"] == hashlib.sha256(Path(base).read_bytes()).hexdigest()
    assert h["layers"] == [12, 12]  # base 8 + head 4, side by side
    s = arrays["state"][17]
    assert np.allclose(_rows(res.artifact_path, s), _rows(base, s), atol=1e-6)  # a head that learned ~nothing
    assert res.metrics["base_loss"] >= 0 and "advantage_mean" in res.metrics


def test_residual_refuses_a_base_of_another_depth_horizon_or_arm(tmp_path):
    d, _, _ = labeled(tmp_path)
    t = slots.create("trainer", "residual_rl")
    deep = _base(tmp_path, d, hidden=(8, 8, 8))
    with pytest.raises(ValueError, match="base's depth"):
        t.train(small("residual_rl"), d, str(tmp_path / "a"), base_artifact=deep)
    short = _base(tmp_path, d, hidden=(8, 8), horizon=5)
    with pytest.raises(ValueError, match=r"\['horizon'\] differ"):
        t.train(small("residual_rl"), d, str(tmp_path / "b"), base_artifact=short)
    with pytest.raises(FileNotFoundError):
        t.train(small("residual_rl"), d, str(tmp_path / "c"), base_artifact=str(tmp_path / "missing"))
    assert not any((tmp_path / x / bc.ARTIFACT_NAME).exists() for x in "abc")


def test_distill_fits_the_teacher_not_the_data(tmp_path):
    d, info, arrays = labeled(tmp_path)
    teacher = _base(tmp_path, d, hidden=(16, 16))
    t = slots.create("trainer", "distill")
    res = t.train(
        {"steps": 400, "batch_size": 32, "hidden": [8, 8], "lr": 0.01, "teacher_weight": 1.0},
        d,
        str(tmp_path / "s"),
        base_artifact=teacher,
    )
    assert res.metrics["teacher_gap"] < res.metrics["data_loss"] or res.metrics["teacher_gap"] < 1e-3
    h, _ = read_artifact(Path(res.artifact_path).read_bytes())
    assert h["layers"] == [8, 8] and h["meta"]["base_artifact_sha256"]
    rows = _upper.teacher_rows(*read_artifact(Path(teacher).read_bytes()), arrays["state"][:3])
    for i in range(3):
        assert np.allclose(rows[i], _rows(teacher, arrays["state"][i]), atol=1e-9)  # as the station runs it


def test_distill_refuses_a_teacher_for_other_joints(tmp_path):
    d, _, _ = labeled(tmp_path)
    other = slots.create("trainer", "bc")
    od = other.example_dataset(tmp_path / "x")
    info, arrays = bc.read_dataset(od)
    import shutil

    shutil.rmtree(od)
    bc.write_dataset(od, {**{k: v for k, v in info.items() if k != "arrays"}, "joints": ["p", "q", "r"]}, arrays)
    teacher = other.train({"steps": 3}, od, str(tmp_path / "t")).artifact_path
    with pytest.raises(ValueError, match=r"\['joints'\] differ"):
        slots.create("trainer", "distill").train({"steps": 2}, d, str(tmp_path / "s"), base_artifact=teacher)
