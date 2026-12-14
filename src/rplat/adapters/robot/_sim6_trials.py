"""Push trials on sim6's table: the "real" station a twin is calibrated against (the twin package may not import MuJoCo).

A trial gives the ball a gentle push: it starts at rest on the table and a constant horizontal force ``force_n`` acts on
it for ``duration_s``, then the sim reads how far the ball got by a fixed time. The ball rolls, so how far it gets
depends on its mass (the push divided by the mass) and on its rolling friction (a drag that does not depend on the
push), and different pushes pull the two apart. Its sliding friction does not matter at these forces, so a fit that
asks for it finds nothing to hold on to: system ID reports that as unidentifiable.

``simulate(values, trial)`` runs one trial on the pinned MJCF with scene values (``physics.ball.mass_kg``,
``physics.ball.friction``, ``physics.tray.friction``...) written over the model. ``HIDDEN`` are the values of the
stand-in real sim: the twin never sees them, only the outcomes (``observe``), with a seeded measurement noise.

Why not spin or slip trials: with a spinning or slipping ball MuJoCo's soft contact makes the ball hop, and the outcome
stops being a smooth function of the friction, which no fit can use. Rolling trials are smooth.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: what the stand-in real sim is made of; a twin starts from the scene's defaults (mass 0.02, rolling friction 0.01) instead
HIDDEN: dict[str, Any] = {"physics.ball.mass_kg": 0.034, "physics.ball.friction": (1.2, 0.005, 0.02)}
END_S = 0.5  # sim seconds from the start of the trial to the reading
PUSH_X0 = -0.2  # m: where the ball starts on the table
TIMESTEP_S = 0.0005  # the trial protocol's step (the cell's 2 ms step makes this ball's contact blow up now and then)
NOISE_M = 0.002  # meters of reading noise on a real outcome


class TrialUnstable(RuntimeError):
    """The sim diverged under these values (a mass or friction too far from sane); no outcome is made up."""


def _model():
    import mujoco

    from rplat import assets
    from rplat.adapters.robot.sim6 import ASSET

    return mujoco.MjModel.from_xml_path(str(assets.asset_path(ASSET)))


_CACHE: dict[str, Any] = {}


def simulate(values: Mapping[str, Any], trial: Mapping[str, float]) -> float:
    """How far (meters, along x) the ball is at ``END_S`` after a push of
    ``trial["force_n"]`` newtons for ``trial["duration_s"]`` seconds. ``values`` are scene values over the model's own; a key this sim does not use is
    ignored."""
    import mujoco

    if "model" not in _CACHE:
        _CACHE["model"] = _model()
    m = _CACHE["model"]
    m.opt.timestep = TIMESTEP_S
    d = mujoco.MjData(m)
    ball, geom = m.body("ball").id, m.geom("ball_geom").id
    saved = (m.body_mass[ball].copy(), m.body_inertia[ball].copy(), m.geom_friction[geom].copy(),
             m.geom_friction[m.geom("tray_floor").id].copy())
    try:
        if "physics.ball.mass_kg" in values:
            mass = float(values["physics.ball.mass_kg"])
            m.body_inertia[ball] = saved[1] * mass / float(saved[0])
            m.body_mass[ball] = mass
        if "physics.ball.friction" in values:
            m.geom_friction[geom] = np.asarray(values["physics.ball.friction"], dtype=float)
        if "physics.tray.friction" in values:
            m.geom_friction[m.geom("tray_floor").id] = np.asarray(values["physics.tray.friction"], dtype=float)
        mujoco.mj_resetData(m, d)
        qadr = m.jnt_qposadr[m.joint("ball_free").id]
        d.qpos[qadr:qadr + 3] = (PUSH_X0, -0.2, 0.02)
        mujoco.mj_forward(m, d)
        force, dur = float(trial["force_n"]), float(trial["duration_s"])
        for k in range(round(END_S / TIMESTEP_S)):
            d.xfrc_applied[ball, 0] = force if k * TIMESTEP_S < dur else 0.0
            mujoco.mj_step(m, d)
            if d.time < (k + 1) * TIMESTEP_S * 0.5:  # MuJoCo resets itself when the state blows up: time jumps back
                raise TrialUnstable("the simulation went unstable under these values")
        x = float(d.qpos[qadr] - PUSH_X0)
        if not np.isfinite(x) or not np.all(np.isfinite(d.qpos)):
            raise TrialUnstable("the simulation went unstable (not finite)")
        return x
    finally:
        m.body_mass[ball], m.body_inertia[ball], m.geom_friction[geom] = saved[0], saved[1], saved[2]
        m.geom_friction[m.geom("tray_floor").id] = saved[3]


def trials(n: int, seed: int) -> list[dict[str, float]]:
    """``n`` distinct pushes, seeded: 0.2 to 0.5 N for 0.04 to 0.1 s."""
    rng = np.random.default_rng([seed, 1])
    f, t = rng.uniform(0.2, 0.5, n), rng.uniform(0.04, 0.1, n)
    return [{"force_n": round(float(a), 4), "duration_s": round(float(b), 4)} for a, b in zip(f, t)]


def observe(trial_list: Sequence[Mapping[str, float]], seed: int, noise_m: float = NOISE_M,
            hidden: Mapping[str, Any] | None = None) -> list[float]:
    """The real outcomes: the hidden sim's results plus seeded reading noise."""
    rng = np.random.default_rng([seed, 2])
    h = HIDDEN if hidden is None else hidden
    return [simulate(h, t) + float(rng.normal(0.0, noise_m)) for t in trial_list]


def public_measurements() -> dict[str, Any]:
    """What a person measuring the stand-in real station could read off it: every scene value except the two the
    twin must identify. Geometry, cameras, the arm's gains and damping, gravity, the table and tray friction, and the
    ball's sliding and torsional friction (elements 0 and 1). Never ``physics.ball.mass_kg`` or the ball's rolling
    friction (element 2): those are in ``HIDDEN`` and reach the twin only through system ID."""
    from rplat.adapters.robot._sim6_scene import raw_scene_values

    out: dict[str, Any] = {}
    for key, item in raw_scene_values().items():
        if key == "physics.ball.mass_kg":
            continue
        if key == "physics.ball.friction":
            out[f"{key}[0]"], out[f"{key}[1]"] = HIDDEN[key][0], HIDDEN[key][1]  # the real values, not the cell's
            continue
        out[key] = item["value"]
    return out
