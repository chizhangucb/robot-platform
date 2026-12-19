"""What the B11 tests share: one sim capture per session, a home with a scene, a fake cloud, and a pipeline run."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improve"))

from b14_kit import MEM, WS, cloud, home, policy  # noqa: E402

from rplat.twin import splat as sp  # noqa: E402
from rplat.twin.align import Similarity  # noqa: E402
from rplat.twin.scene import Scene, scene_from_sim6  # noqa: E402

__all__ = ["MEM", "WS", "cloud", "home", "policy", "twin", "run", "rz", "random_similarity"]


def twin(tmp_path: Path) -> tuple[Any, Scene, Path, Path]:
    """A throwaway platform and an L1 sim6 scene saved where the CLI keeps it."""
    p = home(tmp_path)
    scene = scene_from_sim6()
    d = tmp_path / "twin"
    d.mkdir(parents=True, exist_ok=True)
    scene.save(d / "scene.yaml")
    return p, scene, d, d / "scene.yaml"


def run(p: Any, scene: Scene, d: Path, scene_path: Path, capture: Path, fc: Any, **kw: Any) -> sp.SplatRun:
    args = dict(
        scene=scene,
        twin_dir=d,
        scene_path=scene_path,
        capture_dir=capture,
        target="gpu",
        workspace_id=WS,
        member_id=MEM,
        policy=kw.pop("policy", policy()),
        adapter=fc,
        run_kwargs=dict(poll_s=0.01, mirror_every_s=0.05, teardown_s=1.0),
    )
    args.update(kw)
    return sp.run_pipeline(p, **args)


def rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def random_similarity(seed: int) -> Similarity:
    from rplat.twin.poses import _random_rotation

    rng = np.random.default_rng(seed)
    return Similarity(float(rng.uniform(0.3, 3.0)), _random_rotation(rng), rng.uniform(-5, 5, size=3))
