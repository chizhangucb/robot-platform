"""A small analytic stand-in for a simulator, so the fit logic is tested without MuJoCo."""

import json
import re

import numpy as np

from rplat.twin.sysid import ParamSpec, SysIdError, SysIdResult

MASS, ROLL = "physics.ball.mass_kg", "physics.ball.friction"
HIDDEN_MASS, HIDDEN_ROLL = 0.034, 0.02


def toy(values, trial):
    """outcome = a / mass * 0.001 - b * rolling friction * 2: two features, so the two values can be told apart."""
    return trial["a"] / values[MASS] * 0.001 - trial["b"] * values[ROLL][2] * 2.0


def toy_blind_to_roll(values, trial):
    return trial["a"] / values[MASS] * 0.001


def toy_extra(values, trial):
    """The real thing has a small term the model does not: no value of mass or friction explains it."""
    return toy(values, trial) + 0.002 * np.sin(9.0 * trial["a"] + 3.0 * trial["b"])


def make_trials(n, seed=0):
    rng = np.random.default_rng(seed)
    return [
        {"a": round(float(a), 5), "b": round(float(b), 5)}
        for a, b in zip(rng.uniform(0.1, 1.0, n), rng.uniform(0.0, 0.5, n))
    ]


def real(trials, sim=toy, mass=HIDDEN_MASS, roll=HIDDEN_ROLL, noise=0.0, seed=0):
    rng = np.random.default_rng(seed + 100)
    vals = {MASS: mass, ROLL: (1.2, 0.005, roll)}
    return [sim(vals, t) + float(rng.normal(0, noise)) for t in trials]


def specs(mass_bounds=(0.005, 0.1), roll_bounds=(0.001, 0.05)):
    return [ParamSpec(MASS, *mass_bounds), ParamSpec(ROLL, *roll_bounds, index=2)]


def resigned(d):
    """A result file edited on purpose with its run id made again, as a determined hand-editor would: for tests of
    what a loaded file derives, or of what only ``verify`` can catch. A plain edit is refused on load (the run id
    hashes the fit's numbers)."""
    try:
        return SysIdResult.from_json(json.dumps(d))
    except SysIdError as e:
        m = re.search(r"should name \((sysid-[0-9a-f]{12})\)$", str(e))
        if not m:
            raise
    return SysIdResult.from_json(json.dumps({**d, "run_id": m.group(1)}))
