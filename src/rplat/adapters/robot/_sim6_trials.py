"""Push trials on sim6's table: the "real" station a twin is calibrated against (the twin package may not import MuJoCo).

A trial gives the ball a gentle push: it starts at rest on the table and a constant horizontal force ``force_n`` acts on
it for ``duration_s``, then the sim reads how far the ball got by a fixed time. The ball rolls, so how far it gets
depends on its mass (the push divided by the mass) and on its rolling friction (a drag that does not depend on the
push), and different pushes pull the two apart. Its sliding friction does not matter at these forces, so a fit that
asks for it finds nothing to hold on to: system ID reports that as unidentifiable.

``simulate(values, trial)`` runs one trial on a fresh copy of the pinned MJCF built from the scene values it is given.
The runner honours the scene or refuses it, never quietly runs something else:

* Every ``physics`` value is written into the model: the time step, gravity, the ball's mass, every friction, every
  joint's damping, armature and friction loss, every actuator's gain. A physics key the runner has no place for, a
  value of the wrong shape, or a time step outside ``MIN_TIMESTEP_S`` .. ``MAX_TIMESTEP_S`` (the push protocol's
  stable range: at the cell's own 2 ms the ball's contact blows up) is refused with ``SceneNotHonoured``.
* ``geometry`` values must be the pinned cell's own (the trials run on that geometry); a different one is refused.
* ``cameras`` and ``visual`` values do not touch a push outcome (nothing is rendered) and are not read.
* A physics key the values do not hold keeps the pinned asset's value, and ``effective_config`` says so: it is what
  the trials really ran with, read back from the model after every write, and system ID records it with the fit.
* After the writes the solver's derived constants (inverse weights, subtree masses) are recomputed (``mj_setConst``):
  they were compiled from the asset's mass, and contact would otherwise run the asset's ball.
* A push is exactly ``force_n`` (finite) and ``duration_s`` (above 0, at most ``END_S``); anything else is
  ``TrialRefused``, never an outcome (a NaN duration applies no force and would read 0.0 m).

``REAL`` is the stand-in real station: the cell's physics with the time step it is run at and the ball's ``HIDDEN``
mass and rolling friction. The twin never sees ``HIDDEN``, only the outcomes (``observe``), with a seeded measurement
noise. ``public_measurements`` is what a person measuring that station could write down: everything else.

Why not spin or slip trials: with a spinning or slipping ball MuJoCo's soft contact makes the ball hop, and the outcome
stops being a smooth function of the friction, which no fit can use. Rolling trials are smooth.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: what the stand-in real sim is made of that the twin must identify; a twin starts from the scene's defaults (mass 0.02,
#: rolling friction 0.01) instead
HIDDEN: dict[str, Any] = {"physics.ball.mass_kg": 0.034, "physics.ball.friction": (1.2, 0.005, 0.02)}
REAL_TIMESTEP_S = 0.0005  # the step the stand-in real station runs at, published with its measurements
MIN_TIMESTEP_S = 0.0001  # below this a trial is too slow for a system ID run's time cap
MAX_TIMESTEP_S = 0.0005  # above this the ball's contact blows up under the push protocol (2 ms: 1.2 m rms off at the truth)
END_S = 0.5  # sim seconds from the start of the trial to the reading
PUSH_X0 = -0.2  # m: where the ball starts on the table
GEOMETRY_ATOL = 1e-6  # the pinned cell's geometry is read to 6 decimals (``_sim6_scene``)
NOISE_M = 0.002  # meters of reading noise on a real outcome
_GEOMS = {"physics.ball.friction": "ball_geom", "physics.tray.friction": "tray_floor", "physics.jaw.friction": "jaw_fixed"}
_DOF = {"damping": "dof_damping", "armature": "dof_armature", "frictionloss": "dof_frictionloss"}
_IGNORED = ("cameras", "visual")  # sections a push outcome does not depend on


class TrialUnstable(RuntimeError):
    """The sim diverged under these values (a mass or friction too far from sane); no outcome is made up."""


class SceneNotHonoured(ValueError):
    """A scene value the push trials cannot run as given. Refused by name, never ignored or replaced."""


class TrialRefused(ValueError):
    """A push the protocol cannot run (a duration that is not above 0, a force that is not finite, a missing or
    unknown field). Refused, never read as an outcome: a NaN duration applies no force and would read 0.0 m."""


_CACHE: dict[str, Any] = {}


def _pristine():
    """The pinned model as loaded, never written to: every trial works on its own copy."""
    if "model" not in _CACHE:
        import mujoco

        from rplat import assets
        from rplat.adapters.robot.sim6 import ASSET

        path = assets.asset_path(ASSET)
        _CACHE["model"] = mujoco.MjModel.from_xml_path(str(path))
        _CACHE["asset"] = f"{ASSET}@{assets.sha256_of(path)[:12]}"
    return _CACHE["model"]


def _asset_values() -> dict[str, Any]:
    if "raw" not in _CACHE:
        from rplat.adapters.robot._sim6_scene import raw_scene_values

        _CACHE["raw"] = {k: item["value"] for k, item in raw_scene_values().items()}
    return _CACHE["raw"]


def _joints() -> tuple[str, ...]:
    from rplat.adapters.robot.sim6 import SO101_JOINTS

    return tuple(SO101_JOINTS)


def physics_keys() -> tuple[str, ...]:
    """Every physics key the runner writes into the model (and reads back into ``effective_config``)."""
    keys = ["physics.timestep_s", "physics.gravity_mps2", "physics.ball.mass_kg", *_GEOMS]
    for j in _joints():
        keys += [f"physics.joint.{j}.{f}" for f in _DOF] + [f"physics.actuator.{j}.kp"]
    return tuple(sorted(keys))


def _numbers(key: str, value: Any, size: int) -> np.ndarray:
    """``size`` finite numbers (a scalar when ``size`` is 0), or ``SceneNotHonoured``. A bool or text is not a number."""
    vals = list(value) if isinstance(value, (tuple, list, np.ndarray)) else [value]
    if (size == 0) != (not isinstance(value, (tuple, list, np.ndarray))) or len(vals) != max(size, 1):
        raise SceneNotHonoured(f"{key}: the push trials need {'one number' if size == 0 else f'{size} numbers'}, "
                               f"got {value!r:.60}")
    out = []
    for x in vals:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(x)):
            raise SceneNotHonoured(f"{key}: {x!r:.30} is not a finite number")
        out.append(float(x))
    return np.asarray(out)


def _write(m, key: str, value: Any) -> None:
    """Write one physics value into model ``m``, or refuse it by name."""
    if key == "physics.timestep_s":
        dt = float(_numbers(key, value, 0)[0])
        if not MIN_TIMESTEP_S <= dt <= MAX_TIMESTEP_S:
            raise SceneNotHonoured(f"physics.timestep_s = {dt:g} s: the push trials run between {MIN_TIMESTEP_S:g} and "
                                   f"{MAX_TIMESTEP_S:g} s (above it the ball's contact blows up, below it a run is too "
                                   "slow); set the twin's time step to one the trials can honour")
        m.opt.timestep = dt
    elif key == "physics.gravity_mps2":
        m.opt.gravity[:] = _numbers(key, value, 3)
    elif key == "physics.ball.mass_kg":
        mass = float(_numbers(key, value, 0)[0])
        if mass <= 0:
            raise SceneNotHonoured(f"{key}: a mass is above 0, got {mass!r}")
        ball = m.body("ball").id
        m.body_inertia[ball] = m.body_inertia[ball] * mass / float(m.body_mass[ball])  # a solid ball: inertia scales with mass
        m.body_mass[ball] = mass
    elif key in _GEOMS:
        m.geom_friction[m.geom(_GEOMS[key]).id] = _numbers(key, value, 3)
    else:
        parts = key.split(".")
        if len(parts) == 4 and parts[1] == "joint" and parts[2] in _joints() and parts[3] in _DOF:
            getattr(m, _DOF[parts[3]])[m.joint(parts[2]).dofadr[0]] = float(_numbers(key, value, 0)[0])
        elif len(parts) == 4 and parts[1] == "actuator" and parts[2] in _joints() and parts[3] == "kp":
            kp, a = float(_numbers(key, value, 0)[0]), m.actuator(parts[2]).id
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = kp, -kp  # a position servo: force = kp (target - q)
        else:
            raise SceneNotHonoured(f"{key}: the push trials have no place for this physics value; they write "
                                   f"{', '.join(physics_keys())}")


def _read(m) -> dict[str, Any]:
    """Every physics value the model holds now, by scene key: what a trial on it really runs with."""
    out: dict[str, Any] = {"physics.timestep_s": float(m.opt.timestep), "physics.gravity_mps2": [float(x) for x in m.opt.gravity],
                           "physics.ball.mass_kg": float(m.body_mass[m.body("ball").id])}
    for key, geom in _GEOMS.items():
        out[key] = [float(x) for x in m.geom_friction[m.geom(geom).id]]
    for j in _joints():
        for f, arr in _DOF.items():
            out[f"physics.joint.{j}.{f}"] = float(getattr(m, arr)[m.joint(j).dofadr[0]])
        out[f"physics.actuator.{j}.kp"] = float(m.actuator_gainprm[m.actuator(j).id, 0])
    return dict(sorted(out.items()))


def _build(values: Mapping[str, Any]):
    """A fresh model with ``values`` written in, and what it really holds (``effective_config``). Refuses
    (``SceneNotHonoured``) anything it cannot run as given."""
    if not isinstance(values, Mapping):
        raise SceneNotHonoured(f"scene values are a mapping of key to value, got {type(values).__name__}")
    m = copy.deepcopy(_pristine())
    pinned = _asset_values()
    for key, value in values.items():
        section = key.split(".", 1)[0] if isinstance(key, str) else None
        if section == "physics":
            _write(m, key, value)
        elif section == "geometry":
            want = pinned.get(key)
            got = _numbers(key, value, len(want) if isinstance(want, (tuple, list)) else 0) if want is not None else None
            if want is None or not np.allclose(got, np.atleast_1d(np.asarray(want, dtype=float)), rtol=0.0, atol=GEOMETRY_ATOL):
                raise SceneNotHonoured(f"{key} = {value!r:.60}: the push trials run on the pinned cell's geometry "
                                       f"({want!r:.60}); they cannot honour another")
        elif section not in _IGNORED:
            raise SceneNotHonoured(f"scene key {key!r:.60}: not a key the push trials know")
    import mujoco

    # the solver's derived constants (inverse weights, subtree masses) were compiled from the asset's mass and
    # armature: recompute them from what was written, or contact runs the asset's ball while sim_config says ours
    mujoco.mj_setConst(m, mujoco.MjData(m))
    cfg = {"asset": _CACHE["asset"], "integrator": int(m.opt.integrator), "end_s": END_S, "push_x0_m": PUSH_X0,
           "physics": _read(m)}
    dt = cfg["physics"]["physics.timestep_s"]
    if not MIN_TIMESTEP_S <= dt <= MAX_TIMESTEP_S:  # not given: the asset's own 2 ms step, which the trials cannot run
        raise SceneNotHonoured(f"physics.timestep_s: not given, and the asset's own {dt:g} s is outside the push trials' "
                               f"{MIN_TIMESTEP_S:g} to {MAX_TIMESTEP_S:g} s; give the twin a time step the trials can honour")
    return m, cfg


def effective_config(values: Mapping[str, Any]) -> dict[str, Any]:
    """What a trial with these scene values really runs with: the pinned asset, the integrator, the protocol's reading
    time and start, and every physics value as read back from the model. Refuses what ``simulate`` would refuse."""
    return _build(values)[1]


def simulate(values: Mapping[str, Any], trial: Mapping[str, float]) -> float:
    """How far (meters, along x) the ball is at ``END_S`` after a push of ``trial["force_n"]`` newtons for
    ``trial["duration_s"]`` seconds, on a model built from ``values`` (see the module doc for what is honoured)."""
    import mujoco

    force, dur = _push(trial)
    m, cfg = _build(values)
    dt = cfg["physics"]["physics.timestep_s"]
    d = mujoco.MjData(m)
    ball = m.body("ball").id
    mujoco.mj_resetData(m, d)
    qadr = m.jnt_qposadr[m.joint("ball_free").id]
    d.qpos[qadr:qadr + 3] = (PUSH_X0, -0.2, 0.02)
    mujoco.mj_forward(m, d)
    n = round(END_S / dt)
    pushed = sum(1 for k in range(n) if k * dt < dur)  # the steps that start while the push is on
    done = 0
    for f, steps in ((force, pushed), (0.0, n - pushed)):  # two blocks: the same steps as one at a time, less Python
        d.xfrc_applied[ball, 0] = f
        if steps:
            mujoco.mj_step(m, d, nstep=steps)
        done += steps
        # MuJoCo resets itself (time to 0, forces cleared) when the state blows up and steps on: the clock falls
        # behind the steps run, by at least one step; the bad-acceleration warning counts it too
        if d.time < (done - 0.5) * dt or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            raise TrialUnstable("the simulation went unstable under these values")
    x = float(d.qpos[qadr] - PUSH_X0)
    if not np.isfinite(x) or not np.all(np.isfinite(d.qpos)):
        raise TrialUnstable("the simulation went unstable (not finite)")
    return x


def _push(trial: Any) -> tuple[float, float]:
    """The push's force (N, finite) and duration (s, above 0 and up to ``END_S``), or ``TrialRefused``."""
    if not isinstance(trial, Mapping) or set(trial) != {"force_n", "duration_s"}:
        raise TrialRefused(f"a push is exactly force_n and duration_s, got {trial!r:.80}")
    out = []
    for k in ("force_n", "duration_s"):
        x = trial[k]
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(x)):
            raise TrialRefused(f"{k} must be a finite number, got {x!r:.30}")
        out.append(float(x))
    if not 0 < out[1] <= END_S:
        raise TrialRefused(f"duration_s must be above 0 and at most the {END_S:g} s reading time, got {out[1]!r}")
    return out[0], out[1]


PUSH_FORCE_N = (0.3, 0.6)  # the push protocol's range of forces...
PUSH_DURATION_S = (0.05, 0.12)  # ...and durations. With the solver's weights right (mj_setConst) the ball stops sooner
# than before: a 0.2 N push for 0.04 s moves it 0.6 mm, about the reading noise, and tells nothing. From 0.3 N for
# 0.05 s it moves 6.5 mm, and the strongest push (0.27 m at the hidden values) stays on the table.


def trials(n: int, seed: int) -> list[dict[str, float]]:
    """``n`` distinct pushes, seeded: ``PUSH_FORCE_N`` newtons for ``PUSH_DURATION_S`` seconds."""
    rng = np.random.default_rng([seed, 1])
    f, t = rng.uniform(*PUSH_FORCE_N, n), rng.uniform(*PUSH_DURATION_S, n)
    return [{"force_n": round(float(a), 4), "duration_s": round(float(b), 4)} for a, b in zip(f, t)]


def real_values(hidden: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The stand-in real station's physics, in full: the cell's own, run at ``REAL_TIMESTEP_S``, with the ball's
    ``hidden`` values (``HIDDEN`` by default) over it."""
    raw = {k: v for k, v in _asset_values().items() if k.startswith("physics.")}
    return {**raw, "physics.timestep_s": REAL_TIMESTEP_S, **(HIDDEN if hidden is None else hidden)}


def observe(trial_list: Sequence[Mapping[str, float]], seed: int, noise_m: float = NOISE_M,
            hidden: Mapping[str, Any] | None = None) -> list[float]:
    """The real outcomes: the stand-in real station's results plus seeded reading noise."""
    rng = np.random.default_rng([seed, 2])
    vals = real_values(hidden)
    return [simulate(vals, t) + float(rng.normal(0.0, noise_m)) for t in trial_list]


def public_measurements() -> dict[str, Any]:
    """What a person measuring the stand-in real station could read off it: every scene value except the two the
    twin must identify. Geometry, cameras, the arm's gains and damping, gravity, the step it runs at, the table and
    tray friction, and the ball's sliding and torsional friction (elements 0 and 1). Never ``physics.ball.mass_kg`` or
    the ball's rolling friction (element 2): those are in ``HIDDEN`` and reach the twin only through system ID."""
    real = real_values()
    out: dict[str, Any] = {}
    for key, value in _asset_values().items():
        if key == "physics.ball.mass_kg":
            continue
        if key == "physics.ball.friction":
            out[f"{key}[0]"], out[f"{key}[1]"] = real[key][0], real[key][1]  # the real values, not the cell's
            continue
        out[key] = real.get(key, value)
    return out
