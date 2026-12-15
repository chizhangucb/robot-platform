"""bc: behaviour cloning for the bc_mlp policy, in numpy on the CPU. Deterministic for a fixed seed and dataset.

It reads a *training dataset directory*, the frames of one dataset revision's training view as written by
``rplat.improve.checkpoint`` (never raw sessions: the view and its use checks run before this):

    dataset.json            what the frames are: revision, norm stats, arm, joints, rate, the hash of every array
    state.npy, action.npy   (frames, joints) float64: measured state in, commanded action out
    episode.npy, step.npy   (frames,) int64: which episode (0..), control step index
    weight.npy              (frames,) float64: the revision's mix weight

Every array is hashed against ``dataset.json`` before it is used. Targets: for a frame at step ``s`` of an
episode, row ``i`` is the commanded action at step ``s + i``, or the latest one before it in the same episode (the
arm holds at the end, and a gap left by a frame that may not train is bridged by the last action before it). The
network learns those rows as offsets from the state, over the action std, inputs over the state std, mean squared
error with the mix weights, Adam, minibatches drawn from a generator seeded with the recipe's seed.

The artifact is written to ``out_dir`` through a temporary name and a rename, so a crash leaves no file under the
artifact's name. Run as a job: ``python -c "<JOB_CODE>" --recipe r.json --data DIR --out DIR`` (``JOB_CODE`` calls
``main``; exit 0 and ``result.json``, or exit 1 and the reason on stderr).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rplat.slots import CostEstimate, Trainer, TrainResult, register

DATASET_FORMAT = "rplat.bc_dataset"
DATASET_VERSION = 1
ARRAYS = ("state", "action", "episode", "step", "weight")
ARTIFACT_NAME = "model.bcmlp"
RESULT_NAME = "result.json"
#: what a recipe may set, with the values a recipe that leaves them out gets (conformance passes only some)
DEFAULTS: dict[str, Any] = {"seed": 0, "steps": 2000, "batch_size": 256, "lr": 1e-3, "hidden": [64, 64],
                            "horizon": 10}
DATASET_KEYS = frozenset({"format", "version", "revision_id", "revision_digest", "norm", "arm", "joints", "units",
                          "rate_hz", "episodes", "frames", "arrays"})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe with defaults for what it leaves out. Unknown keys and bad values are refused by name."""
    if not isinstance(recipe, Mapping):
        raise ValueError("a recipe is a mapping")
    unknown = sorted(set(recipe) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown recipe key(s) {unknown}; bc takes {sorted(DEFAULTS)}")
    r = {**DEFAULTS, **dict(recipe)}
    for k in ("seed", "steps", "batch_size", "horizon"):
        v = r[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < (0 if k == "seed" else 1):
            raise ValueError(f"{k} must be a whole number >= {0 if k == 'seed' else 1}, got {v!r}")
    lr = r["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"lr must be a finite number > 0, got {lr!r}")
    hid = r["hidden"]
    if (not isinstance(hid, (list, tuple)) or not hid
            or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in hid)):
        raise ValueError(f"hidden must list layer sizes, whole numbers 1 to 4096, got {hid!r}")
    r["hidden"] = list(hid)
    r["lr"] = float(lr)
    return r


# ---------------------------------------------------------------- the dataset directory


def write_dataset(path: str | Path, info: Mapping[str, Any], arrays: Mapping[str, Any]) -> dict[str, Any]:
    """Write a training dataset directory. ``info`` holds every key of ``dataset.json`` but ``arrays``; returns the
    ``dataset.json`` body written."""
    import numpy as np

    d = Path(path)
    d.mkdir(parents=True, exist_ok=False)
    if set(arrays) != set(ARRAYS):
        raise ValueError(f"a dataset has exactly the arrays {list(ARRAYS)}")
    hashes = {}
    for name in ARRAYS:
        a = np.ascontiguousarray(arrays[name])
        f = d / f"{name}.npy"
        np.save(f, a, allow_pickle=False)
        hashes[name] = _sha(f)
    body = {**dict(info), "arrays": hashes}
    check_dataset_info(body)
    (d / "dataset.json").write_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    return body


def check_dataset_info(info: Any) -> dict[str, Any]:
    if not isinstance(info, dict) or set(info) != DATASET_KEYS:
        got = set(info) if isinstance(info, dict) else set()
        raise ValueError(f"dataset.json has missing keys {sorted(DATASET_KEYS - got)} and unknown keys "
                         f"{sorted(got - DATASET_KEYS)}")
    if info["format"] != DATASET_FORMAT or info["version"] != DATASET_VERSION:
        raise ValueError(f"not a {DATASET_FORMAT} v{DATASET_VERSION} dataset")
    joints = info["joints"]
    if not isinstance(joints, list) or not joints or len(set(joints)) != len(joints):
        raise ValueError("dataset joints must name each joint once")
    hz = info["rate_hz"]
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not (math.isfinite(hz) and hz > 0):
        raise ValueError(f"dataset rate_hz must be a finite number > 0, got {hz!r}")
    if not isinstance(info["arrays"], dict) or set(info["arrays"]) != set(ARRAYS):
        raise ValueError(f"dataset arrays must hash exactly {list(ARRAYS)}")
    return info


def read_dataset(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """``dataset.json`` and the arrays, each array checked against its recorded hash, shapes against each other."""
    import numpy as np

    d = Path(path)
    try:
        info = json.loads((d / "dataset.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{d}: no readable dataset.json: {e}") from None
    check_dataset_info(info)
    arrays = {}
    for name in ARRAYS:
        f = d / f"{name}.npy"
        data = f.read_bytes()
        if hashlib.sha256(data).hexdigest() != info["arrays"][name]:
            raise ValueError(f"{f.name} does not hold the bytes dataset.json records")
        import io

        arrays[name] = np.load(io.BytesIO(data), allow_pickle=False)
    n, j = len(arrays["state"]), len(info["joints"])
    if n < 1 or n != info["frames"]:
        raise ValueError(f"the dataset has {n} frames, dataset.json says {info['frames']}")
    if arrays["state"].shape != (n, j) or arrays["action"].shape != (n, j):
        raise ValueError(f"state and action must be ({n}, {j})")
    for k in ("episode", "step", "weight"):
        if arrays[k].shape != (n,):
            raise ValueError(f"{k} must have one value per frame")
    for k in ("state", "action", "weight"):
        if not np.all(np.isfinite(arrays[k])):
            raise ValueError(f"{k} holds NaN or infinity")
    if np.any(arrays["weight"] < 0) or not np.any(arrays["weight"] > 0):
        raise ValueError("weights must be >= 0 and not all zero")
    return info, arrays


def chunk_targets(arrays: Mapping[str, Any], horizon: int) -> Any:
    """(frames, horizon, joints): row i of frame k is the action at step(k) + i, or the latest one before it in the
    same episode."""
    import numpy as np

    ep, step, act = arrays["episode"], arrays["step"], arrays["action"]
    out = np.empty((len(ep), horizon, act.shape[1]))
    for e in np.unique(ep):
        idx = np.nonzero(ep == e)[0]
        order = idx[np.argsort(step[idx], kind="stable")]
        st = step[order]
        if len(st) > 1 and not np.all(np.diff(st) > 0):
            raise ValueError(f"episode {int(e)} repeats a control step")
        for i in range(horizon):
            at = np.searchsorted(st, st + i, side="right") - 1
            out[order, i, :] = act[order[at]]
    return out


# ---------------------------------------------------------------- training


def fit(info: Mapping[str, Any], arrays: Mapping[str, Any], recipe: Mapping[str, Any]) -> tuple[list[Any], dict[str, float]]:
    """Train the network. Returns its arrays and metrics. Deterministic: one seeded generator, float64 throughout."""
    import numpy as np

    from rplat.adapters.policy.bc_mlp import init_weights

    r = check_recipe(recipe)
    norm = info["norm"]
    n = len(info["joints"])
    mu = np.asarray(norm["state_mean"], dtype=np.float64)
    sd = np.asarray(norm["state_std"], dtype=np.float64)
    asd = np.asarray(norm["action_std"], dtype=np.float64)
    if mu.shape != (n,) or sd.shape != (n,) or asd.shape != (n,) or np.any(sd <= 0) or np.any(asd <= 0):
        raise ValueError("norm must give a mean and a positive std per joint")
    H = r["horizon"]
    state = arrays["state"]
    x = (state - mu) / sd
    y = ((chunk_targets(arrays, H) - state[:, None, :]) / asd).reshape(len(state), H * n)
    w = arrays["weight"].astype(np.float64)
    w = w / w.mean()
    sizes = [n, *r["hidden"], H * n]
    params = init_weights(sizes, r["seed"])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    rng = np.random.default_rng(r["seed"] + 1)
    N, B = len(x), min(r["batch_size"], len(x))
    order, pos = rng.permutation(N), 0
    layers = len(params) // 2
    loss = float("nan")
    for t in range(1, r["steps"] + 1):
        if pos + B > N:
            order, pos = rng.permutation(N), 0
        idx = order[pos:pos + B]
        pos += B
        xb, yb, wb = x[idx], y[idx], w[idx][:, None]
        hs = [xb]
        h = xb
        for i in range(layers):
            h = h @ params[2 * i] + params[2 * i + 1]
            if i < layers - 1:
                h = np.tanh(h)
            hs.append(h)
        err = hs[-1] - yb
        loss = float(np.mean(wb * err * err))
        g = 2.0 * wb * err / err.size
        grads = [None] * len(params)
        for i in reversed(range(layers)):
            grads[2 * i] = hs[i].T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ params[2 * i].T) * (1.0 - hs[i] * hs[i])
        lr_t = r["lr"] * math.sqrt(1 - b2 ** t) / (1 - b1 ** t)
        for k, p in enumerate(params):
            m[k] = b1 * m[k] + (1 - b1) * grads[k]
            v[k] = b2 * v[k] + (1 - b2) * grads[k] * grads[k]
            p -= lr_t * m[k] / (np.sqrt(v[k]) + eps)
        if not math.isfinite(loss):
            raise FloatingPointError(f"training diverged at step {t}: loss is not finite")
    full = forward_all(params, x)
    final = float(np.mean(w[:, None] * (full - y) ** 2))
    if not math.isfinite(final):
        raise FloatingPointError("training diverged: the final loss is not finite")
    return params, {"loss": final, "last_batch_loss": loss, "frames": float(N),
                    "episodes": float(len(np.unique(arrays["episode"]))), "steps": float(r["steps"])}


def forward_all(params: list[Any], x: Any) -> Any:
    from rplat.adapters.policy.bc_mlp import forward

    return forward(params, x)


@register("trainer", "bc")
class BcTrainer(Trainer):
    """Behaviour cloning for bc_mlp, numpy on the CPU. Free, deterministic for a fixed seed and dataset."""

    CAPABILITIES = frozenset()

    def example_dataset(self, workdir: Path) -> str:
        """A tiny synthetic dataset: two episodes of one arm moving along a line, with identity stats."""
        import numpy as np

        joints = ["a", "b", "c"]
        k = np.arange(20, dtype=np.float64)
        state = np.stack([0.01 * k, -0.02 * k, 0.005 * k], axis=1)
        state = np.concatenate([state, state + 0.1])
        info = {"format": DATASET_FORMAT, "version": DATASET_VERSION, "revision_id": None, "revision_digest": None,
                "norm": {"stats_id": None, "stats_digest": None, "state_mean": [0.0] * 3, "state_std": [1.0] * 3,
                         "action_std": [1.0] * 3, "action_min": [-1.0] * 3, "action_max": [1.0] * 3},
                "arm": "follower", "joints": joints, "units": "rad", "rate_hz": 30.0, "episodes": ["e0", "e1"],
                "frames": 40}
        arrays = {"state": state, "action": state + 0.01, "episode": np.repeat(np.arange(2), 20).astype(np.int64),
                  "step": np.concatenate([np.arange(20), np.arange(20)]).astype(np.int64),
                  "weight": np.ones(40)}
        d = Path(workdir) / "bc_dataset"
        write_dataset(d, info, arrays)
        return str(d)

    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate:
        check_recipe(recipe)
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError("num_frames must be a whole number >= 0")
        return CostEstimate(0.0, "estimate", "numpy on this machine's CPU: no charge")

    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        from rplat.adapters.policy.bc_mlp import FORMAT, FORMAT_VERSION, pack

        if base_artifact is not None:
            raise self._unsupported("finetune")
        r = check_recipe(recipe)
        info, arrays = read_dataset(dataset_dir)
        t0 = time.perf_counter()
        params, metrics = fit(info, arrays, r)
        seconds = time.perf_counter() - t0
        header = {"format": FORMAT, "version": FORMAT_VERSION, "arm": info["arm"], "joints": info["joints"],
                  "units": info["units"], "horizon": r["horizon"], "dt": 1.0 / float(info["rate_hz"]),
                  "activation": "tanh", "layers": r["hidden"], "arrays": [], "norm": info["norm"],
                  "meta": {"trainer": "bc", "recipe": r, "seed": r["seed"], "revision_id": info["revision_id"],
                           "revision_digest": info["revision_digest"], "rate_hz": float(info["rate_hz"]),
                           "dataset_sha256": hashlib.sha256((Path(dataset_dir) / "dataset.json").read_bytes()).hexdigest(),
                           "episodes": len(info["episodes"]), "frames": int(info["frames"]),
                           "metrics": metrics}}
        data = pack(header, params)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        art = out / ARTIFACT_NAME
        tmp = out / f".{ARTIFACT_NAME}.{os.getpid()}.part"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, art)
        finally:
            if tmp.exists():
                tmp.unlink()
        return TrainResult(artifact_path=str(art), metrics=metrics, cost_usd=0.0,
                           log=f"trained {int(metrics['steps'])} steps on {int(metrics['frames'])} frames "
                               f"in {seconds:.2f} s, loss {metrics['loss']:.6f}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="rplat bc trainer job")
    ap.add_argument("--recipe", required=True, help="recipe JSON file")
    ap.add_argument("--data", required=True, help="training dataset directory")
    ap.add_argument("--out", required=True, help="where the artifact goes")
    a = ap.parse_args(argv)
    try:
        recipe = json.loads(Path(a.recipe).read_text())
        t0 = time.perf_counter()
        res = BcTrainer().train(recipe, a.data, a.out)
        body = {"artifact": Path(res.artifact_path).name, "metrics": res.metrics, "log": res.log,
                "seconds": time.perf_counter() - t0}
        out = Path(a.out) / RESULT_NAME
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(body, sort_keys=True))
        os.replace(tmp, out)
    except Exception as e:  # noqa: BLE001 (the job's exit status and stderr are its report)
        print(f"bc training failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(res.log)
    return 0


#: what a job process runs (``python -c JOB_CODE <args>``): importing the module, not running it as ``__main__``,
#: so its adapter registers as itself
JOB_CODE = "import sys; from rplat.adapters.trainer.bc import main; sys.exit(main(sys.argv[1:]))"
