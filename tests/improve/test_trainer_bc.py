"""bc trainer: deterministic for a fixed seed and dataset, reads only a checked dataset, chunk targets in order."""
import json

import numpy as np
import pytest

from rplat import slots
from rplat.adapters.trainer import bc


def test_same_seed_and_data_give_the_same_bytes_another_seed_does_not(tmp_path):
    t = slots.create("trainer", "bc")
    data = t.example_dataset(tmp_path)
    r = {"steps": 40, "batch_size": 16, "hidden": [8], "seed": 5}
    a = t.train(r, data, str(tmp_path / "a")).artifact_path
    b = t.train(r, data, str(tmp_path / "b")).artifact_path
    c = t.train({**r, "seed": 6}, data, str(tmp_path / "c")).artifact_path
    assert open(a, "rb").read() == open(b, "rb").read()
    assert open(a, "rb").read() != open(c, "rb").read()


def test_a_changed_array_is_refused(tmp_path):
    t = slots.create("trainer", "bc")
    data = t.example_dataset(tmp_path)
    arr = np.load(f"{data}/state.npy")
    arr[0, 0] += 1
    np.save(f"{data}/state.npy", arr)
    with pytest.raises(ValueError, match="does not hold the bytes"):
        t.train({"steps": 1}, data, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("recipe, why", [({"stpes": 1}, "unknown recipe key"), ({"lr": float("nan")}, "lr"),
                                         ({"hidden": []}, "hidden"), ({"seed": -1}, "seed"),
                                         ({"horizon": True}, "horizon")])
def test_a_bad_recipe_is_refused_by_name(tmp_path, recipe, why):
    t = slots.create("trainer", "bc")
    with pytest.raises(ValueError, match=why):
        t.train(recipe, t.example_dataset(tmp_path), str(tmp_path / "out"))


def test_chunk_targets_hold_at_the_end_and_bridge_gaps():
    arrays = {"episode": np.array([0, 0, 0, 1, 1]), "step": np.array([10, 11, 13, 0, 1]),
              "action": np.array([[1.0], [2.0], [4.0], [7.0], [8.0]])}
    t = bc.chunk_targets(arrays, 4)[:, :, 0]
    assert t[0].tolist() == [1, 2, 2, 4]  # step 12 was not trainable: the last action before it holds
    assert t[2].tolist() == [4, 4, 4, 4]  # end of the episode: the arm holds
    assert t[3].tolist() == [7, 8, 8, 8]  # never the next episode's actions


def test_a_repeated_step_in_one_episode_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        bc.chunk_targets({"episode": np.array([0, 0]), "step": np.array([3, 3]), "action": np.zeros((2, 1))}, 2)


def test_the_job_entry_point_writes_the_artifact_and_reports_failure_by_exit_status(tmp_path, capsys):
    t = slots.create("trainer", "bc")
    data = t.example_dataset(tmp_path)
    rf = tmp_path / "r.json"
    rf.write_text(json.dumps({"steps": 5}))
    assert bc.main(["--recipe", str(rf), "--data", data, "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / bc.ARTIFACT_NAME).exists() and (tmp_path / "out" / bc.RESULT_NAME).exists()
    rf.write_text(json.dumps({"steps": 0}))
    assert bc.main(["--recipe", str(rf), "--data", data, "--out", str(tmp_path / "bad")]) == 1
    assert "steps" in capsys.readouterr().err
    assert not (tmp_path / "bad" / bc.ARTIFACT_NAME).exists()
