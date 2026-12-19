"""What the C02 rollout tests share: a home with ten simulated stations made from one template over two sites, three
trained checkpoints (good, a second good one, a deliberately worse one) measured on this host, people who may and
may not roll out, and the good checkpoint promoted on every station as its starting point."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improve"))

from a10_kit import RATE, WS, recipe_dict, train_small  # noqa: E402
from a11_kit import _measure, people  # noqa: E402

from rplat.platform import Platform  # noqa: E402

N = 10


@dataclass
class Fleet:
    home: Path
    good: str
    good2: str
    worse: str
    template_id: str
    names: list[str]
    alice: str  # a person, Admin and Engineer: may roll out
    oscar: str  # a person, Operator only: may not
    agent: str  # an agent member with the Engineer role: may not


def seeded(
    *,
    regress: set[str] = frozenset(),
    incomplete: set[str] = frozenset(),
    error: set[str] = frozenset(),
    calls: list | None = None,
):
    """A trial runner for ``check_regression`` with outcomes fixed in advance, by station id: at a station in
    ``regress`` the baseline always succeeds and the candidate always fails; in ``incomplete`` no trial is judged;
    in ``error`` it raises; elsewhere both always succeed. ``calls`` collects the station ids it ran on."""
    from _helpers.judge_kit import sim_truth_id

    from rplat.schema import Trial

    def run(platform, plan, **kw):
        sid = plan.trials[0].station_id
        if calls is not None:
            calls.append(sid)
        if sid in error:
            raise RuntimeError(f"seeded failure at {sid}")
        base = min(plan.trials, key=lambda s: s.index).checkpoint_id
        out = []
        for s in plan.trials:
            if sid in incomplete:
                ok = None
            elif sid in regress:
                ok = s.checkpoint_id == base
            else:
                ok = True
            out.append(
                platform.meta.put(
                    Trial(
                        workspace_id=plan.workspace_id,
                        plan_id=plan.id,
                        index=s.index,
                        checkpoint_id=s.checkpoint_id,
                        station_id=s.station_id,
                        initial_condition=s.initial_condition,
                        success=ok,
                        judge_id=sim_truth_id(platform.meta, plan.workspace_id),
                    )
                )
            )
        return out

    return run


def build(home: Path) -> Fleet:
    from rplat.fleet.template import create_fleet, save_template, template_from_wiring, wiring_for
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint
    from rplat.improve.promote import promote
    from rplat.safety import reset_stations
    from rplat.schema import derived_id
    from rplat.station.discovery import SimWiring

    reset_stations()
    t = train_small(home)
    p = t.platform
    extra = {}
    for name, over in (("good2", {"seed": 1}), ("worse", {"steps": 5})):
        extra[name] = train_checkpoint(
            p,
            revision_id=t.revised.revision.id,
            recipe=TrainRecipe.from_dict(recipe_dict(name=name, **over)),
            member_id=t.member,
        ).checkpoint.id
    good = t.outcome.checkpoint.id
    for ck in (good, *extra.values()):
        _measure(p, ck)
    tpl, _ = save_template(p.meta, template_from_wiring(WS, "t", SimWiring(control_hz=RATE), True))
    made = create_fleet(p, workspace_id=WS, template=tpl, n=N, sites=["site-1", "site-2"], allow_fakes=True)
    ppl = people(p.meta, WS)
    for st in made.stations:
        promote(
            p,
            good,
            station=st.name,
            member_id=ppl.alice_member,
            workspace_id=WS,
            wiring=wiring_for(tpl, st.name),
            allow_fakes=True,
        )
    reset_stations()
    return Fleet(
        home,
        good,
        extra["good2"],
        extra["worse"],
        tpl.id,
        [s.name for s in made.stations],
        ppl.alice_member,
        derived_id("mem", WS, "user:oscar@example.com"),
        ppl.agent_member,
    )


@pytest.fixture(scope="session")
def fleet_golden(tmp_path_factory) -> Fleet:
    return build(tmp_path_factory.mktemp("c02") / "home")


@pytest.fixture
def fleet(fleet_golden, tmp_path) -> tuple[Platform, Fleet]:
    """A copy of the golden home for one test (``tmp_path / "home"``, the ``home`` fixture's RPLAT_HOME)."""
    from rplat.safety import reset_stations

    reset_stations()
    home = tmp_path / "home"
    shutil.copytree(fleet_golden.home, home)
    return Platform.ephemeral(home), Fleet(**{**fleet_golden.__dict__, "home": home})


def template(p: Platform, f: Fleet) -> Any:
    from rplat.schema import Template

    return p.meta.get(Template, f.template_id)
