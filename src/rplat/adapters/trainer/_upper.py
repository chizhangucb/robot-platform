"""What the upper rungs (C04) share: recipe checks, the value baseline, base artifacts, the artifact write, the job.

Every upper rung trains the same ``bc_mlp`` network as rung 1, in numpy on the CPU, from a labeled training dataset
directory (``bc.LABELED_VERSION``: control source, takeover phase and episode outcome per frame), so its checkpoint
goes through the one training path and the one set of start checks. What differs is what each frame weighs or what
it is fit to:

- ``dagger_weighted``: correction frames weigh more, the policy's own frames less, and the policy frames just before
  a takeover (the mistakes a person stepped in for) not at all.
- ``recap_lite``: frames weigh ``exp(advantage / beta)``, capped, where the advantage is the discounted episode
  outcome minus a value baseline fit to it.
- ``residual_rl``: a residual head over a frozen base checkpoint, fit with the same advantage weights to what the
  base gets wrong; the base and head are packed as one network.
- ``distill``: a student fit to a teacher checkpoint's chunks on the dataset's states.

A base artifact (residual's base, distill's teacher) is read once from its file, its sha256 is of those bytes, and it
must be for the dataset's arm, joints, units, rate and the recipe's horizon, or it is refused by name.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from rplat.adapters.trainer import bc

ARTIFACT_NAME = bc.ARTIFACT_NAME
RESULT_NAME = bc.RESULT_NAME
#: takeover phases in which a person is correcting the arm
CORRECTION_PHASES = frozenset({"takeover_start", "correcting"})


# ---------------------------------------------------------------- recipes


def _whole(lo: int) -> Callable[[str, Any], Any]:
    def check(k: str, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise ValueError(f"{k} must be a whole number >= {lo}, got {v!r}")
        return v
    return check


def _number(lo: float, hi: float, lo_open: bool = False) -> Callable[[str, Any], Any]:
    def check(k: str, v: Any) -> float:
        ok = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and \
            (v > lo if lo_open else v >= lo) and v <= hi
        if not ok:
            raise ValueError(f"{k} must be a finite number in {'(' if lo_open else '['}{lo:g}, {hi:g}], got {v!r}")
        return float(v)
    return check


def _layers(k: str, v: Any) -> list[int]:
    if (not isinstance(v, (list, tuple)) or not v
            or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in v)):
        raise ValueError(f"{k} must list layer sizes, whole numbers 1 to 4096, got {v!r}")
    return list(v)


WHOLE0, WHOLE1 = _whole(0), _whole(1)
#: the advantage settings recap_lite and residual_rl share: (default, check)
ADVANTAGE_KEYS: dict[str, tuple[Any, Callable[[str, Any], Any]]] = {
    "gamma": (0.99, _number(0.0, 1.0, lo_open=True)),
    "beta": (0.3, _number(0.0, 100.0, lo_open=True)),
    "max_weight": (10.0, _number(1.0, 1000.0)),
    "value_hidden": ([32], _layers),
    "value_steps": (500, WHOLE1),
}


def check_recipe(name: str, recipe: Any, extra: Mapping[str, tuple[Any, Callable[[str, Any], Any]]]) -> dict[str, Any]:
    """The recipe with defaults for what it leaves out: bc's keys (checked by bc) plus ``extra``. Unknown keys and bad
    values are refused by name."""
    if not isinstance(recipe, Mapping):
        raise ValueError("a recipe is a mapping")
    known = set(bc.DEFAULTS) | set(extra)
    unknown = sorted(set(recipe) - known)
    if unknown:
        raise ValueError(f"unknown recipe key(s) {unknown}; {name} takes {sorted(known)}")
    r = bc.check_recipe({k: v for k, v in recipe.items() if k in bc.DEFAULTS})
    for k, (default, check) in extra.items():
        r[k] = check(k, recipe[k] if k in recipe else default)
    return r


def train_keys(extra: Mapping[str, Any]) -> frozenset[str]:
    """The keys a recipe file's ``train`` section states for this trainer (every one, none left to a default)."""
    return frozenset(set(bc.DEFAULTS) - {"horizon"} | set(extra))


# ---------------------------------------------------------------- weights


def advantage_weights(info: Mapping[str, Any], arrays: Mapping[str, Any], x: Any, w: Any, r: Mapping[str, Any]
                      ) -> tuple[Any, dict[str, float]]:
    """``exp(A / beta)`` capped at ``max_weight``, times the mix weight ``w``, mean 1. ``A`` is the discounted outcome
    ``gamma ** (last step - step) * R`` (R 1 for a success, 0 for a failure) minus a value network fit to it on the
    normalized state. An episode whose outcome is unknown is refused: an outcome is never guessed."""
    import numpy as np

    from rplat.adapters.policy.bc_mlp import forward, init_weights

    outcome = bc.label_of(info, arrays, "outcome")
    ep, step = arrays["episode"], arrays["step"]
    unknown = sorted({int(e) for e in ep[outcome == "unknown"]})
    if unknown:
        names = [info["episodes"][e] if 0 <= e < len(info["episodes"]) else e for e in unknown[:5]]
        raise ValueError(f"episodes {names} have no known outcome: the advantage needs success or failure for every "
                         "episode, so the run is refused")
    reward = (outcome == "success").astype(np.float64)
    last = np.zeros(len(ep), dtype=np.int64)
    for e in np.unique(ep):
        m = ep == e
        last[m] = int(step[m].max())
    g = (r["gamma"] ** (last - step).astype(np.float64)) * reward
    sizes = [x.shape[1], *r["value_hidden"], 1]
    vparams = init_weights(sizes, r["seed"] + 7)
    bc.train_mlp(vparams, x, g[:, None], w, seed=r["seed"] + 7, steps=r["value_steps"], batch_size=r["batch_size"],
                 lr=r["lr"])
    v = forward(vparams, x)[:, 0]
    adv = g - v
    aw = np.minimum(np.exp(np.clip(adv / r["beta"], -50.0, 50.0)), r["max_weight"])
    out = w * aw
    if not np.all(np.isfinite(out)) or not np.any(out > 0):
        raise ValueError("every frame's advantage weight is zero or not finite: nothing to train on")
    out = out / out.mean()
    ess = float(out.sum() ** 2 / np.sum(out * out))
    eps = np.unique(ep)
    succ = sum(1 for e in eps if reward[ep == e][0] > 0)
    return out, {"value_loss": float(np.mean(w * (v - g) ** 2)), "advantage_mean": float(adv.mean()),
                 "advantage_std": float(adv.std()), "effective_frames": ess, "success_episodes": float(succ),
                 "failure_episodes": float(len(eps) - succ)}


# ---------------------------------------------------------------- base artifacts


def read_base(path: str, info: Mapping[str, Any], horizon: int, what: str) -> tuple[dict[str, Any], list[Any], str]:
    """A base ``bc_mlp`` artifact's header, arrays and the sha256 of the bytes read (once). A missing file raises
    ``FileNotFoundError``; one for another arm, joint list, units, rate or horizon is refused by name."""
    from rplat.adapters.policy.bc_mlp import read_artifact

    data = Path(path).read_bytes()
    h, arrays = read_artifact(data)
    want = {"arm": info["arm"], "joints": list(info["joints"]), "units": info["units"], "horizon": horizon,
            "dt": 1.0 / float(info["rate_hz"])}
    got = {k: h[k] for k in want}
    bad = sorted(k for k in want if want[k] != got[k])
    if bad:
        raise ValueError(f"the {what} artifact does not fit this dataset and recipe: {bad} differ "
                         f"({ {k: got[k] for k in bad} } against { {k: want[k] for k in bad} })")
    return h, arrays, hashlib.sha256(data).hexdigest()


def fold_norm(header: Mapping[str, Any], arrays: list[Any], norm: Mapping[str, Any]) -> list[Any]:
    """The base network rewritten to read and write in ``norm``'s units instead of its own: the same absolute chunk for
    the same state, exactly (affine folds into the first and last layers)."""
    import numpy as np

    hn = header["norm"]
    mu_b, sd_b = np.asarray(hn["state_mean"]), np.asarray(hn["state_std"])
    asd_b = np.asarray(hn["action_std"])
    mu, sd, asd = np.asarray(norm["state_mean"]), np.asarray(norm["state_std"]), np.asarray(norm["action_std"])
    out = [np.array(a, dtype=np.float64) for a in arrays]
    w0 = out[0]
    out[1] = out[1] + ((mu - mu_b) / sd_b) @ w0
    out[0] = (sd / sd_b)[:, None] * w0
    scale = np.tile(asd_b / asd, header["horizon"])
    out[-2] = out[-2] * scale[None, :]
    out[-1] = out[-1] * scale
    return out


def merge(base: list[Any], head: list[Any]) -> list[Any]:
    """One network whose output is ``base``'s plus ``head``'s, exactly: hidden layers side by side (block diagonal),
    the last layers summed. Both need the same depth."""
    import numpy as np

    if len(base) != len(head):
        raise ValueError(f"the base has {len(base) // 2 - 1} hidden layers, the head {len(head) // 2 - 1}: a residual "
                         "head has the base's depth")
    layers = len(base) // 2
    out = []
    for i in range(layers):
        wb, bb, wh, bh = base[2 * i], base[2 * i + 1], head[2 * i], head[2 * i + 1]
        if i == 0:
            out += [np.concatenate([wb, wh], axis=1), np.concatenate([bb, bh])]
        elif i < layers - 1:
            w = np.zeros((wb.shape[0] + wh.shape[0], wb.shape[1] + wh.shape[1]))
            w[:wb.shape[0], :wb.shape[1]] = wb
            w[wb.shape[0]:, wb.shape[1]:] = wh
            out += [w, np.concatenate([bb, bh])]
        else:
            out += [np.concatenate([wb, wh], axis=0), bb + bh]
    return out


def teacher_rows(header: Mapping[str, Any], arrays: list[Any], state: Any) -> Any:
    """What the teacher policy commands for each state: ``(frames, horizon, joints)`` absolute joint positions, as
    ``bc_mlp.infer`` gives them (its own normalization, clipped to its own action range)."""
    import numpy as np

    from rplat.adapters.policy.bc_mlp import forward

    hn = header["norm"]
    mu, sd, asd = np.asarray(hn["state_mean"]), np.asarray(hn["state_std"]), np.asarray(hn["action_std"])
    n, h = len(header["joints"]), header["horizon"]
    y = forward(arrays, (state - mu) / sd).reshape(len(state), h, n)
    rows = state[:, None, :] + y * asd[None, None, :]
    return np.clip(rows, np.asarray(hn["action_min"]), np.asarray(hn["action_max"]))


# ---------------------------------------------------------------- the artifact and the job


def write_artifact(name: str, info: Mapping[str, Any], r: Mapping[str, Any], params: list[Any],
                   metrics: Mapping[str, float], dataset_sha: str, out_dir: str, seconds: float,
                   base_sha: str | None = None) -> Any:
    """Write the ``bc_mlp`` artifact under ``out_dir`` through a temporary name and a rename (a crash leaves nothing
    under the artifact's name), and return the ``TrainResult``."""
    from rplat.adapters.policy.bc_mlp import FORMAT, FORMAT_VERSION, pack
    from rplat.slots import TrainResult

    layers = [int(params[2 * i].shape[1]) for i in range(len(params) // 2 - 1)]
    for k, v in metrics.items():
        if not math.isfinite(v):
            raise FloatingPointError(f"metric {k} is not finite: training diverged")
    header = {"format": FORMAT, "version": FORMAT_VERSION, "arm": info["arm"], "joints": info["joints"],
              "units": info["units"], "horizon": r["horizon"], "dt": 1.0 / float(info["rate_hz"]),
              "activation": "tanh", "layers": layers, "arrays": [], "norm": info["norm"],
              "meta": {"trainer": name, "recipe": dict(r), "seed": r["seed"], "revision_id": info["revision_id"],
                       "revision_digest": info["revision_digest"], "rate_hz": float(info["rate_hz"]),
                       "dataset_sha256": dataset_sha, "episodes": len(info["episodes"]),
                       "frames": int(info["frames"]), "metrics": dict(metrics), "base_artifact_sha256": base_sha}}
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
    return TrainResult(artifact_path=str(art), metrics=dict(metrics), cost_usd=0.0,
                       log=f"{name}: trained {r['steps']} steps on {int(info['frames'])} frames in {seconds:.2f} s, "
                           f"loss {metrics['loss']:.6f}")


def job_main(trainer: Any, argv: list[str] | None) -> int:
    """A job process: ``--recipe r.json --data DIR --out DIR [--base FILE]``. Exit 0 with ``result.json`` written, or
    exit 1 with the reason on stderr."""
    import argparse

    ap = argparse.ArgumentParser(prog=f"rplat {trainer.ADAPTER_NAME} trainer job")
    ap.add_argument("--recipe", required=True, help="recipe JSON file")
    ap.add_argument("--data", required=True, help="training dataset directory")
    ap.add_argument("--out", required=True, help="where the artifact goes")
    ap.add_argument("--base", default=None, help="base checkpoint artifact (residual base, distill teacher)")
    a = ap.parse_args(argv)
    try:
        recipe = json.loads(Path(a.recipe).read_text())
        t0 = time.perf_counter()
        res = trainer.train(recipe, a.data, a.out, base_artifact=a.base)
        body = {"artifact": Path(res.artifact_path).name, "metrics": res.metrics, "log": res.log,
                "seconds": time.perf_counter() - t0}
        out = Path(a.out) / RESULT_NAME
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(body, sort_keys=True))
        os.replace(tmp, out)
    except Exception as e:  # noqa: BLE001 (the job's exit status and stderr are its report)
        print(f"{trainer.ADAPTER_NAME} training failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(res.log)
    return 0


def example_labeled_dataset(workdir: Path, name: str) -> str:
    """A tiny labeled dataset (v2): a teleop demo that succeeds, a policy episode a person corrects (takeover start,
    correcting, handback) that succeeds, and a policy episode that fails. Identity stats."""
    import numpy as np

    L = bc.LABELS
    joints = ["a", "b", "c"]
    k = np.arange(20, dtype=np.float64)
    line = np.stack([0.01 * k, -0.02 * k, 0.005 * k], axis=1)
    state = np.concatenate([line, line + 0.1, line - 0.1])
    action = state + 0.01
    action[40:] = state[40:] - 0.01  # the failing policy pushes the wrong way
    src = (["human"] * 20 + ["policy"] * 8 + ["human"] * 8 + ["policy"] * 4 + ["policy"] * 20)
    phase = (["autonomous"] * 20 + ["autonomous"] * 8 + ["takeover_start"] + ["correcting"] * 6 + ["handback"]
             + ["autonomous"] * 4 + ["autonomous"] * 20)
    outcome = ["success"] * 40 + ["failure"] * 20
    info = {"format": bc.DATASET_FORMAT, "version": bc.LABELED_VERSION, "revision_id": None, "revision_digest": None,
            "norm": {"stats_id": None, "stats_digest": None, "state_mean": [0.0] * 3, "state_std": [1.0] * 3,
                     "action_std": [1.0] * 3, "action_min": [-1.0] * 3, "action_max": [1.0] * 3},
            "arm": "follower", "joints": joints, "units": "rad", "rate_hz": 30.0, "episodes": ["e0", "e1", "e2"],
            "frames": 60, "labels": L}
    arrays = {"state": state, "action": action, "episode": np.repeat(np.arange(3), 20).astype(np.int64),
              "step": np.tile(np.arange(20), 3).astype(np.int64), "weight": np.ones(60),
              "source": np.asarray([L["source"].index(s) for s in src], dtype=np.int64),
              "phase": np.asarray([L["phase"].index(p) for p in phase], dtype=np.int64),
              "outcome": np.asarray([L["outcome"].index(o) for o in outcome], dtype=np.int64)}
    d = Path(workdir) / f"{name}_dataset"
    bc.write_dataset(d, info, arrays)
    return str(d)
