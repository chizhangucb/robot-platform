"""lerobot: trains LeRobot's ACT or Diffusion policy on the CPU, through the optional ``lerobot`` extra.

It reads the same *training dataset directory* as ``bc`` (``rplat.bc_dataset`` v1, written by
``rplat.improve.checkpoint.export_view`` from a revision's ``TrainingView`` with its use checks; never raw
sessions), each array checked against the hash ``dataset.json`` records (``bc.read_dataset``). It writes one
``model.rplerobot`` artifact that the ``lerobot_act`` or ``lerobot_diffusion`` policy loads.

Targets, like ``bc``'s: for a frame at control step ``s`` of an episode, the row for offset ``i`` is the commanded
action at step ``s + i`` (the latest at or before it in the same episode), as an offset from the measured state at
``s`` over the action std. ACT learns offsets ``0 .. chunk_size - 1``; Diffusion learns ``horizon`` rows starting
``n_obs_steps - 1`` steps back and reads the states at ``s - n_obs_steps + 1 .. s``. A row past the episode's last
step is padding (``action_is_pad``, masked out of the loss), a step before its first takes the first value, as
LeRobot's own loader pads. The revision's mix weights pick the minibatches (drawn with replacement, in proportion to
the weight), so a weight is honoured without changing LeRobot's loss.

The recipe (``check_recipe``): ``policy`` (act or diffusion), ``seed``, ``steps``, ``batch_size``, ``lr``,
``weight_decay``, ``grad_clip``, ``threads`` (torch CPU threads while training) and ``model`` (the policy's model
settings, ``rplat.adapters.policy.lerobot.check_model``). Unknown keys and bad values are refused by name. SmolVLA is
refused: it reads camera images and an instruction, and the training dataset holds neither.

The artifact is written to ``out_dir`` through a temporary name and a rename, so a crash leaves no file under the
artifact's name. Run as a job: ``python -c "<JOB_CODE>" --recipe r.json --data DIR --out DIR`` (exit 0 and
``result.json``, or exit 1 and the reason on stderr).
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

ARTIFACT_NAME = "model.rplerobot"
RESULT_NAME = "result.json"
KINDS = ("act", "diffusion")
DEFAULTS: dict[str, Any] = {"policy": "act", "seed": 0, "steps": 300, "batch_size": 32, "lr": 1e-4,
                            "weight_decay": 1e-4, "grad_clip": 10.0, "threads": 2, "model": {}}
MAX_THREADS = 64


def check_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """The recipe with defaults for what it leaves out. Unknown keys and bad values are refused by name."""
    from rplat.adapters.policy.lerobot import check_model

    if not isinstance(recipe, Mapping):
        raise ValueError("a recipe is a mapping")
    unknown = sorted(set(recipe) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown recipe key(s) {unknown}; lerobot takes {sorted(DEFAULTS)}")
    r = {**DEFAULTS, **dict(recipe)}
    if r["policy"] == "smolvla":
        raise ValueError("policy smolvla reads camera images and an instruction; the training dataset holds joint "
                         "states and actions only (the training view carries no images): refused")
    if r["policy"] not in KINDS:
        raise ValueError(f"policy must be one of {list(KINDS)}, got {r['policy']!r}")
    for k, lo in (("seed", 0), ("steps", 1), ("batch_size", 1), ("threads", 1)):
        v = r[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise ValueError(f"{k} must be a whole number >= {lo}, got {v!r}")
    if r["threads"] > MAX_THREADS:
        raise ValueError(f"threads must be at most {MAX_THREADS}, got {r['threads']}")
    for k, positive in (("lr", True), ("weight_decay", False), ("grad_clip", True)):
        v = r[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (positive and v == 0):
            raise ValueError(f"{k} must be a finite number {'> 0' if positive else '>= 0'}, got {v!r}")
        r[k] = float(v)
    r["model"] = check_model(r["policy"], r["model"])
    return r


def frame_index(arrays: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """Per frame: the frames of its episode sorted by step (an index array per episode), its place in that order,
    and its episode's sorted steps. Refuses an episode that repeats a step."""
    import numpy as np

    ep, step = arrays["episode"], arrays["step"]
    for name, a in (("episode", ep), ("step", step)):
        if a.dtype.kind not in "iu":
            raise ValueError(f"{name} must hold whole numbers, the dataset has {a.dtype}")
    orders: dict[int, Any] = {}
    steps: dict[int, Any] = {}
    for e in np.unique(ep):
        idx = np.nonzero(ep == e)[0]
        order = idx[np.argsort(step[idx], kind="stable")]
        st = step[order]
        if len(st) > 1 and not np.all(np.diff(st) > 0):
            raise ValueError(f"episode {int(e)} repeats a control step")
        orders[int(e)], steps[int(e)] = order, st
    return orders, steps, ep


def at_offsets(arrays: Mapping[str, Any], name: str, offsets: Any) -> tuple[Any, Any]:
    """(frames, len(offsets), width) values of ``arrays[name]`` at step + offset in the same episode (the latest at
    or before it; before the first step, the first), and (frames, len(offsets)) True where step + offset is past the
    episode's last step."""
    import numpy as np

    orders, steps, ep = frame_index(arrays)
    src = arrays[name]
    offsets = np.asarray(offsets, dtype=np.int64)
    out = np.empty((len(ep), len(offsets), src.shape[1]))
    pad = np.zeros((len(ep), len(offsets)), dtype=bool)
    for e, order in orders.items():
        st = steps[e]
        want = st[:, None] + offsets[None, :]  # (frames of e, offsets)
        at = np.searchsorted(st, want, side="right") - 1
        at = np.clip(at, 0, len(st) - 1)
        out[order] = src[order[at]]
        pad[order] = want > st[-1]
    return out, pad


def training_tensors(info: Mapping[str, Any], arrays: Mapping[str, Any], kind: str,
                     model: Mapping[str, Any]) -> dict[str, Any]:
    """Every frame's LeRobot inputs and targets as float32 tensors, normalized with the dataset's norm."""
    import numpy as np
    import torch

    from rplat.adapters.policy.lerobot import obs_steps

    norm = info["norm"]
    n = len(info["joints"])
    mu, sd, asd = (np.asarray(norm[k], dtype=np.float64) for k in ("state_mean", "state_std", "action_std"))
    if mu.shape != (n,) or sd.shape != (n,) or asd.shape != (n,) or np.any(sd <= 0) or np.any(asd <= 0):
        raise ValueError("norm must give a mean and a positive std per joint")
    state = arrays["state"]
    k = obs_steps(kind, model)
    if kind == "act":
        acts, pad = at_offsets(arrays, "action", range(model["chunk_size"]))
        x = (state - mu) / sd
    else:
        start = 1 - k
        acts, pad = at_offsets(arrays, "action", range(start, start + model["horizon"]))
        hist, _ = at_offsets(arrays, "state", range(start, 1))
        x = (hist - mu) / sd
    y = (acts - state[:, None, :]) / asd
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("the normalized frames hold NaN or infinity")
    xs = torch.from_numpy(x.astype(np.float32))
    return {"observation.state": xs, "observation.environment_state": xs,
            "action": torch.from_numpy(y.astype(np.float32)), "action_is_pad": torch.from_numpy(pad)}


def fit(policy: Any, tensors: Mapping[str, Any], weight: Any, r: Mapping[str, Any]) -> dict[str, float]:
    """Train ``policy.model`` in place. Returns the metrics. Seeded: one generator picks the batches, torch's global
    generator (dropout, noise, VAE samples) is seeded for the run and put back after it."""
    import numpy as np
    import torch

    from rplat.adapters.policy.lerobot import _fork_rng

    model = policy.model
    w = torch.from_numpy(np.asarray(weight, dtype=np.float64))
    if w.ndim != 1 or len(w) != len(tensors["action"]) or bool((w < 0).any()) or not bool((w > 0).any()):
        raise ValueError("weights must be >= 0, one per frame, not all zero")
    g = torch.Generator().manual_seed(int(r["seed"]) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])
    B = int(r["batch_size"])
    first = last = float("nan")
    losses: list[float] = []
    threads = torch.get_num_threads()
    torch.set_num_threads(int(r["threads"]))
    try:
        with _fork_rng(int(r["seed"]) + 2):
            model.train()
            for t in range(1, int(r["steps"]) + 1):
                idx = torch.multinomial(w, B, replacement=True, generator=g)
                batch = {k: v[idx] for k, v in tensors.items()}
                loss, _ = model.forward(batch)
                lv = float(loss.detach())
                if not math.isfinite(lv):
                    raise FloatingPointError(f"training diverged at step {t}: loss is not finite")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), r["grad_clip"])
                opt.step()
                if t == 1:
                    first = lv
                losses.append(lv)
                last = lv
    finally:
        model.eval()
        torch.set_num_threads(threads)
    for p in model.parameters():
        if not bool(torch.isfinite(p).all()):
            raise FloatingPointError("training diverged: a weight is NaN or infinity")
    tail = losses[-min(len(losses), 20):]
    return {"loss": float(np.mean(tail)), "first_loss": first, "last_batch_loss": last,
            "frames": float(len(w)), "steps": float(r["steps"])}


@register("trainer", "lerobot")
class LeRobotTrainer(Trainer):
    """Trains LeRobot ACT or Diffusion on the CPU from a training dataset directory. Free on this machine."""

    CAPABILITIES = frozenset()
    REQUIRES = ("pkg:lerobot", "pkg:torch")
    BLOCKS = "LeRobot training (ACT, Diffusion)"

    def example_dataset(self, workdir: Path) -> str:
        """A tiny synthetic dataset: two episodes of one arm moving along a line, with identity stats."""
        import numpy as np

        from rplat.adapters.trainer.bc import DATASET_FORMAT, DATASET_VERSION, write_dataset

        k = np.arange(20, dtype=np.float64)
        state = np.stack([0.01 * k, -0.02 * k, 0.005 * k], axis=1)
        state = np.concatenate([state, state + 0.1])
        info = {"format": DATASET_FORMAT, "version": DATASET_VERSION, "revision_id": None, "revision_digest": None,
                "norm": {"stats_id": None, "stats_digest": None, "state_mean": [0.0] * 3, "state_std": [1.0] * 3,
                         "action_std": [1.0] * 3, "action_min": [-1.0] * 3, "action_max": [1.0] * 3},
                "arm": "follower", "joints": ["a", "b", "c"], "units": "rad", "rate_hz": 30.0,
                "episodes": ["e0", "e1"], "frames": 40}
        arrays = {"state": state, "action": state + 0.01, "episode": np.repeat(np.arange(2), 20).astype(np.int64),
                  "step": np.concatenate([np.arange(20), np.arange(20)]).astype(np.int64), "weight": np.ones(40)}
        d = Path(workdir) / "lerobot_dataset"
        write_dataset(d, info, arrays)
        return str(d)

    def estimate_cost(self, recipe: Mapping[str, Any], num_frames: int) -> CostEstimate:
        check_recipe(recipe)
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError("num_frames must be a whole number >= 0")
        return CostEstimate(0.0, "estimate", "torch on this machine's CPU: no charge")

    def train(self, recipe: Mapping[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult:
        from rplat import slots
        from rplat.adapters.policy.lerobot import build_model, check_header, lerobot_version
        from rplat.adapters.trainer.bc import read_dataset

        if base_artifact is not None:
            raise self._unsupported("finetune")
        r = check_recipe(recipe)
        info, arrays = read_dataset(dataset_dir)
        # the digest recorded is of the dataset.json that was parsed: bytes read again must say the same, or refused
        raw = (Path(dataset_dir) / "dataset.json").read_bytes()
        if json.loads(raw) != info:
            raise ValueError("dataset.json changed while it was read: refused")
        dataset_sha = hashlib.sha256(raw).hexdigest()
        t0 = time.perf_counter()
        policy = slots.create("policy", f"lerobot_{r['policy']}", arm=info["arm"], joints=info["joints"],
                              dt=1.0 / float(info["rate_hz"]), units=info["units"], seed=r["seed"], model=r["model"])
        header = check_header({**policy.header, "norm": dict(info["norm"])})
        model = build_model(header)
        policy.install(header, model, None)
        tensors = training_tensors(info, arrays, r["policy"], r["model"])
        metrics = fit(policy, tensors, arrays["weight"], r)
        seconds = time.perf_counter() - t0
        import torch

        policy.header = {**header, "meta": {
            "trainer": "lerobot", "lerobot": lerobot_version(), "torch": torch.__version__, "recipe": r,
            "seed": r["seed"], "revision_id": info["revision_id"], "revision_digest": info["revision_digest"],
            "rate_hz": float(info["rate_hz"]), "dataset_sha256": dataset_sha, "episodes": len(info["episodes"]),
            "frames": int(info["frames"]), "metrics": metrics}}
        data = policy.to_bytes()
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
                           log=f"trained {r['policy']} {int(metrics['steps'])} steps on {int(metrics['frames'])} "
                               f"frames in {seconds:.2f} s on the CPU, loss {metrics['first_loss']:.4f} -> "
                               f"{metrics['loss']:.4f}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="rplat lerobot trainer job")
    ap.add_argument("--recipe", required=True, help="recipe JSON file")
    ap.add_argument("--data", required=True, help="training dataset directory")
    ap.add_argument("--out", required=True, help="where the artifact goes")
    a = ap.parse_args(argv)
    out = Path(a.out) / RESULT_NAME
    tmp = out.with_suffix(".part")
    res = None
    try:
        recipe = json.loads(Path(a.recipe).read_text())
        t0 = time.perf_counter()
        res = LeRobotTrainer().train(recipe, a.data, a.out)
        body = {"artifact": Path(res.artifact_path).name, "metrics": res.metrics, "log": res.log,
                "seconds": time.perf_counter() - t0}
        tmp.write_text(json.dumps(body, sort_keys=True))
        os.replace(tmp, out)
    except Exception as e:  # noqa: BLE001 (the job's exit status and stderr are its report)
        # all or nothing: a job that fails leaves no artifact and no result behind
        for f in (tmp, Path(res.artifact_path) if res is not None else None):
            if f is not None and f.exists():
                f.unlink()
        print(f"lerobot training failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(res.log)
    return 0


#: what a job process runs (``python -c JOB_CODE <args>``)
JOB_CODE = "import sys; from rplat.adapters.trainer.lerobot import main; sys.exit(main(sys.argv[1:]))"
