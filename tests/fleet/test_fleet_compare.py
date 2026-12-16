"""Cross-station comparison on stored trials: a station problem stands out, a policy problem does not."""
import math

import pytest

from rplat.fleet.compare import ResultError, check_fleet_plan, compare_fleet, diff_interval
from rplat.schema import InitialCondition, Station, Trial, TrialPlan, new_id

WS = new_id("ws")


class Fleet:
    def __init__(self, n=10, sites=2, trials=20, ws=WS):
        self.ws = ws
        self.sites = {new_id("site"): f"site-{i + 1}" for i in range(sites)}
        site_ids = list(self.sites)
        per = n // sites
        self.stations = [Station(workspace_id=ws, name=f"t-{i + 1:02d}", site_id=site_ids[min(i // per, sites - 1)])
                         for i in range(n)]
        self.ck = new_id("ck")
        specs, index = [], 0
        for p in range(trials):
            ic = InitialCondition(seed=p, arm_start={"follower": [0.0] * 6})
            for st in self.stations:
                specs.append({"index": index, "station_id": st.id, "pair": p, "initial_condition": ic,
                              "checkpoint_id": self.ck})
                index += 1
        self.plan = TrialPlan(workspace_id=ws, task_id=new_id("task"), task_version=1, checkpoint_ids=(self.ck,),
                              trials=specs, sequential=False)

    def trials(self, outcome):
        """``outcome(station_index, pair)`` gives success (None: unjudged; the string "skip": no trial stored)."""
        idx = {st.id: i for i, st in enumerate(self.stations)}
        out = []
        for s in self.plan.trials:
            ok = outcome(idx[s.station_id], s.pair)
            if ok == "skip":
                continue
            out.append(Trial(workspace_id=self.ws, plan_id=self.plan.id, index=s.index, checkpoint_id=self.ck,
                             station_id=s.station_id, initial_condition=s.initial_condition, success=ok))
        return out

    def compare(self, outcome, **kw):
        return compare_fleet(self.plan, self.trials(outcome), self.stations, self.sites, **kw)


def baseline(i, p):
    """About 55 in 100: the scripted baseline's rate on sim6, the same seeds succeeding on every good station."""
    return p % 20 in (0, 1, 2, 5, 6, 7, 8, 15, 16, 18, 19)


def test_newcombe_hybrid_score_matches_the_published_table():
    # Newcombe 1998, Stat Med 17:873, Table II, method 10
    for (k1, n1, k2, n2), (lo, hi) in {(56, 70, 48, 80): (0.0524, 0.3339), (9, 10, 3, 10): (0.1705, 0.8090),
                                       (10, 10, 0, 20): (0.6791, 1.0)}.items():
        d, a, b = diff_interval(k1, n1, k2, n2, 0.95)
        assert math.isclose(d, k1 / n1 - k2 / n2)
        assert round(a, 4) == lo and round(b, 4) == hi


def test_a_side_with_no_trials_says_nothing():
    assert diff_interval(0, 0, 5, 10, 0.95)[1:] == (-1.0, 1.0)


def test_a_seeded_bad_station_stands_out():
    f = Fleet()
    r = f.compare(lambda i, p: False if i == 6 else baseline(i, p))
    assert r.diagnosis == "station"
    assert r.flagged == ["t-07"]
    bad = r.stations[6]
    assert bad.flag == "worse" and bad.k == 0 and bad.n == 20 and bad.diff_ci[1] < 0
    assert bad.rest_n == 80 and bad.vs == "site"  # the other four of its site
    assert all(row.flag is None for i, row in enumerate(r.stations) if i != 6)
    assert "t-07 is worse than the rest of its site: 0/20 against 44/80" in r.reasons[0]
    # its site does not stand out: the flagged station is left out of the site comparison
    assert all(s.flag is None for s in r.sites)
    assert r.sites[1].n == 80
    assert "t-07" in r.text() and "worse" in r.text()


def test_a_uniformly_low_fleet_is_the_policy_not_a_station():
    f = Fleet(trials=60)  # enough trials to rule out a station effect of 0.25
    r = f.compare(lambda i, p: p % 5 == 0, target=0.8)
    assert r.flagged == [] and r.diagnosis == "policy" and not r.exploratory
    assert "the policy, not a station" in r.reasons[0]
    r = f.compare(lambda i, p: p % 5 == 0)
    assert r.diagnosis == "consistent"
    assert r.fleet.k == 120 and r.fleet.n == 600 and r.fleet.ci[0] < 0.2 < r.fleet.ci[1]
    # the same fleet with 20 trials could not have seen a station effect of 0.25: no claim either way
    assert Fleet().compare(lambda i, p: p % 5 == 0, target=0.8).diagnosis == "inconclusive"


def test_a_fleet_that_meets_its_target_is_consistent():
    r = Fleet(trials=60).compare(lambda i, p: p != 3, target=0.5)
    assert r.diagnosis == "consistent" and "not shown below the target" in r.reasons[0]


def test_a_station_alone_at_its_site_is_compared_with_the_fleet():
    f = Fleet(n=3, sites=2, trials=30)  # site-1 holds t-01, site-2 holds t-02 and t-03
    r = f.compare(lambda i, p: False if i == 0 else baseline(i, p))
    assert r.stations[0].vs == "fleet" and r.stations[0].rest_n == 60 and r.flagged == ["t-01"]


def test_a_bad_site_stands_out_when_no_single_station_does():
    f = Fleet(trials=40)
    r = f.compare(lambda i, p: (p % 10 < 2) if i >= 5 else (p % 10 < 8))
    assert r.flagged == []
    assert r.diagnosis == "site"
    assert [s.flag for s in r.sites] == ["better", "worse"]


def test_unjudged_trials_make_it_incomplete_never_consistent():
    f = Fleet()
    r = f.compare(lambda i, p: None if (i == 2 and p == 0) else baseline(i, p))
    assert r.diagnosis == "incomplete" and r.fleet.pending == 1
    assert any("t-03 (1)" in x for x in r.reasons)
    r = f.compare(lambda i, p: "skip" if i == 4 else baseline(i, p))
    assert r.diagnosis == "incomplete" and r.stations[4].n == 0 and r.stations[4].pending == 20
    assert any("no judged trial at t-05" in x for x in r.reasons)


def test_a_flag_still_stands_with_other_trials_pending():
    r = Fleet().compare(lambda i, p: None if (i == 1 and p == 0) else (False if i == 6 else baseline(i, p)))
    assert r.diagnosis == "station" and r.flagged == ["t-07"]
    assert any("have no judged outcome" in x for x in r.reasons)


def test_a_station_off_template_is_a_station_problem_and_out_of_the_rest():
    f = Fleet()
    r = f.compare(baseline, mismatches={f.stations[3].id: ["control rate 50 Hz, the template's is 30 Hz"]})
    assert r.diagnosis == "station" and r.flagged == ["t-04"]
    assert r.stations[3].flag == "mismatch" and r.stations[0].rest_n == 60  # t-02, t-03, t-05
    assert "does not match the template" in r.reasons[0]


def test_too_few_trials_are_labelled_exploratory():
    f = Fleet(trials=5)
    r = f.compare(baseline)
    assert r.exploratory and "not ruled out" in r.exploratory_reasons[0]
    assert Fleet(n=2, sites=1, trials=400).compare(lambda i, p: p % 2 == 0).exploratory is False


def test_station_flags_use_the_bonferroni_level():
    r = Fleet().compare(baseline, alpha=0.05)
    assert math.isclose(r.station_level, 1 - 0.05 / 10)
    assert math.isclose(r.site_level, 1 - 0.05 / 2)


def test_two_stations_per_site_flag_only_the_bad_one():
    # round 1: with one mate the site test is symmetric, so the good mate was flagged "better" and the site went to 0/0
    r = Fleet(n=4, sites=2, trials=100).compare(lambda i, p: i != 0)
    assert r.diagnosis == "station" and r.flagged == ["t-01"]
    assert r.stations[0].flag == "worse" and r.stations[0].vs == "fleet"  # one mate is too few: against the fleet
    assert r.stations[1].flag is None
    assert r.sites[0].n == 100 and r.sites[0].notes == ()  # site-1 is still compared, through t-02


def test_three_stations_per_site_at_a_high_rate_flag_only_the_bad_one():
    r = Fleet(n=6, sites=2, trials=100).compare(lambda i, p: i != 0)
    assert r.flagged == ["t-01"]
    assert [s.flag for s in r.sites] == [None, None] and all(s.n for s in r.sites)


def test_a_station_flagged_against_its_site_must_also_differ_from_the_fleet():
    f = Fleet(n=9, sites=3, trials=60)
    # site-1: t-01 at 0.5 between mates at 0.2; the fleet runs at 0.5, so t-01 is only unlike its own site
    r = f.compare(lambda i, p: (p % 2 == 0) if i == 0 else (p % 5 == 0) if i < 3 else (p % 2 == 0))
    assert r.stations[0].vs == "site" and r.stations[0].diff_ci[0] > 0  # better than its site ...
    assert r.stations[0].fleet_diff_ci[0] <= 0 <= r.stations[0].fleet_diff_ci[1]  # ... not than the fleet
    assert r.stations[0].flag is None


def test_a_site_whose_every_station_is_worse_is_a_site_problem():
    r = Fleet(n=4, sites=2, trials=100).compare(lambda i, p: i >= 2)
    assert r.flagged == [] and r.diagnosis == "site"
    assert [s.flag for s in r.sites] == ["worse", "better"] and r.sites[0].n == 200


def test_a_site_left_with_no_station_says_so():
    f = Fleet(n=4, sites=2, trials=100)
    r = f.compare(lambda i, p: i != 0, mismatches={f.stations[1].id: ["control rate 50 Hz, the template's is 30 Hz"]})
    assert r.flagged == ["t-01", "t-02"] and r.sites[0].n == 0
    assert r.sites[0].notes and "not compared" in r.sites[0].notes[0]
    assert any("site-1" in x and "not compared" in x for x in r.reasons)


def test_two_stations_that_differ_are_not_told_apart():
    r = Fleet(n=2, sites=1, trials=100).compare(lambda i, p: i != 0)
    assert r.diagnosis == "station" and r.flagged == ["t-01", "t-02"]
    assert {s.flag for s in r.stations} == {"differs"}
    assert any("cannot say which" in x for x in r.reasons)


def test_missing_outcomes_never_move_a_verdict_onto_a_station():
    # round 1 (Codex): identical outcomes on every shared seed; t-01's failures are unjudged. Unmatched, t-01 looked
    # better and its mate worse. On matched judged seeds nothing differs, and the run is incomplete.
    r = Fleet(n=4, sites=2, trials=100).compare(lambda i, p: (p < 50) if i != 0 else (True if p < 50 else None))
    assert r.flagged == [] and r.diagnosis == "incomplete"
    assert r.stations[0].pairs == 50 and r.stations[0].diff == 0
    assert r.stations[1].diff == 0 and r.stations[1].pairs == 50


def test_too_few_trials_to_see_a_difference_are_inconclusive_never_consistent():
    # round 1: 0/5 against 3/5 is not flagged at this power, and said "it is the policy's"
    r = Fleet(n=2, sites=1, trials=5).compare(lambda i, p: False if i == 0 else p < 3)
    assert r.flagged == [] and r.diagnosis == "inconclusive"
    assert "policy" not in " ".join(r.reasons) and r.exploratory
    r = Fleet(n=4, sites=1, trials=5).compare(lambda i, p: False if i == 0 else p < 3, target=0.9)
    assert r.flagged == [] and r.diagnosis == "inconclusive"
    assert any("below the target" in x and "not ruled out" in x for x in r.reasons)


@pytest.mark.parametrize("kw", [{"level": float("nan")}, {"alpha": 0}, {"alpha": True}, {"target": 1.5},
                                {"min_effect": float("inf")}])
def test_bad_settings_are_refused(kw):
    with pytest.raises(ResultError):
        Fleet(n=3, sites=1, trials=2).compare(baseline, **kw)


def test_trials_that_break_the_plan_are_refused():
    f = Fleet(n=3, sites=1, trials=2)
    good = f.trials(baseline)
    other = Fleet(n=3, sites=1, trials=2)
    def trial(**kw):
        base = {"workspace_id": WS, "plan_id": f.plan.id, "index": 0, "checkpoint_id": f.ck,
                "station_id": f.stations[0].id, "initial_condition": good[0].initial_condition, "success": True}
        return Trial(**{**base, **kw})

    cases = {
        "belongs to plan": [trial(plan_id=other.plan.id), *good[1:]],
        "two results": [*good, trial()],
        "the plan says": [trial(station_id=f.stations[1].id), *good[1:]],
        "initial condition": [trial(initial_condition=InitialCondition(seed=99)), *good[1:]],
        "another workspace": [trial(workspace_id=new_id("ws")), *good[1:]],
    }
    for words, trials in cases.items():
        with pytest.raises(ResultError, match=words):
            compare_fleet(f.plan, trials, f.stations, f.sites)


def test_a_plan_that_is_not_a_fleet_plan_is_refused():
    f = Fleet(n=3, sites=1, trials=2)
    specs = [s.model_dump() for s in f.plan.trials]
    specs[4]["station_id"] = f.stations[0].id  # pair 1 runs station 0 twice
    bad = TrialPlan(workspace_id=WS, task_id=f.plan.task_id, task_version=1, checkpoint_ids=(f.ck,), trials=specs)
    with pytest.raises(ResultError, match="each of two or more stations once|does not run the same stations"):
        check_fleet_plan(bad)
    specs = [s.model_dump() for s in f.plan.trials]
    specs[5]["initial_condition"] = InitialCondition(seed=7).model_dump()
    bad = TrialPlan(workspace_id=WS, task_id=f.plan.task_id, task_version=1, checkpoint_ids=(f.ck,), trials=specs)
    with pytest.raises(ResultError, match="one initial condition"):
        check_fleet_plan(bad)
    two = TrialPlan(workspace_id=WS, task_id=f.plan.task_id, task_version=1, checkpoint_ids=(f.ck, new_id("ck")),
                    trials=[s.model_dump() for s in f.plan.trials])
    with pytest.raises(ResultError, match="one checkpoint"):
        check_fleet_plan(two)
    with pytest.raises(ResultError, match="not given"):
        compare_fleet(f.plan, [], f.stations[:2], f.sites)
