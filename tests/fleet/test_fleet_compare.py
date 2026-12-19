"""Cross-station comparison on stored trials: a station problem stands out, a policy problem does not."""

import math

import pytest

from rplat.fleet.compare import ResultError, check_fleet_plan, compare_fleet, diff_interval
from rplat.schema import InitialCondition, Station, Trial, TrialPlan, new_id

WS = new_id("ws")


class Fleet:
    def __init__(self, n=10, sites=2, trials=20, ws=WS, sizes=None):
        """``n`` stations over ``sites`` (the last site takes what is left), or ``sizes`` stations at each site."""
        self.ws = ws
        if sizes is None:
            per = n // sites
            sizes = [per] * (sites - 1) + [n - per * (sites - 1)]
        self.sites = {new_id("site"): f"site-{i + 1}" for i in range(len(sizes))}
        site_ids = [sid for sid, size in zip(self.sites, sizes) for _ in range(size)]
        self.stations = [
            Station(workspace_id=ws, name=f"t-{i + 1:02d}", site_id=site_ids[i]) for i in range(len(site_ids))
        ]
        self.ck = new_id("ck")
        specs, index = [], 0
        for p in range(trials):
            ic = InitialCondition(seed=p, arm_start={"follower": [0.0] * 6})
            for st in self.stations:
                specs.append(
                    {"index": index, "station_id": st.id, "pair": p, "initial_condition": ic, "checkpoint_id": self.ck}
                )
                index += 1
        self.plan = TrialPlan(
            workspace_id=ws,
            task_id=new_id("task"),
            task_version=1,
            checkpoint_ids=(self.ck,),
            trials=specs,
            sequential=False,
        )

    def trials(self, outcome):
        """``outcome(station_index, pair)`` gives success (None: unjudged; the string "skip": no trial stored)."""
        idx = {st.id: i for i, st in enumerate(self.stations)}
        out = []
        for s in self.plan.trials:
            ok = outcome(idx[s.station_id], s.pair)
            if ok == "skip":
                continue
            out.append(
                Trial(
                    workspace_id=self.ws,
                    plan_id=self.plan.id,
                    index=s.index,
                    checkpoint_id=self.ck,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=ok,
                )
            )
        return out

    def compare(self, outcome, **kw):
        return compare_fleet(self.plan, self.trials(outcome), self.stations, self.sites, **kw)


def baseline(i, p):
    """About 55 in 100: the scripted baseline's rate on sim6, the same seeds succeeding on every good station."""
    return p % 20 in (0, 1, 2, 5, 6, 7, 8, 15, 16, 18, 19)


def test_newcombe_hybrid_score_matches_the_published_table():
    # Newcombe 1998, Stat Med 17:873, Table II, method 10
    for (k1, n1, k2, n2), (lo, hi) in {
        (56, 70, 48, 80): (0.0524, 0.3339),
        (9, 10, 3, 10): (0.1705, 0.8090),
        (10, 10, 0, 20): (0.6791, 1.0),
    }.items():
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


def test_a_bad_station_alone_at_its_site_cannot_be_told_from_its_site():
    # round 2: a site of one station that is worse is a site problem, the reason says it cannot tell the two apart
    f = Fleet(n=3, sites=2, trials=30)  # site-1 holds t-01, site-2 holds t-02 and t-03
    r = f.compare(lambda i, p: False if i == 0 else baseline(i, p))
    assert r.flagged == [] and r.diagnosis == "site"
    assert [s.flag for s in r.sites] == ["worse", None] and r.sites[0].test.rest_n == 60
    assert any("one station compared (t-01)" in x and "cannot tell the site from that station" in x for x in r.reasons)
    # its mates at the other site are compared only with each other: nothing is put on them
    assert r.stations[1].fleet_test.rest == ("t-03",) and r.stations[1].flag is None


def test_a_bad_site_stands_out_when_no_single_station_does():
    f = Fleet(trials=40)
    r = f.compare(lambda i, p: (p % 10 < 2) if i >= 5 else (p % 10 < 8))
    assert r.flagged == []
    assert r.diagnosis == "site"
    assert [s.flag for s in r.sites] == [None, "worse"]  # never "better" against a site problem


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
    assert [s.flag for s in r.sites] == ["worse", None] and r.sites[0].n == 200


def test_a_site_left_with_no_station_says_so():
    f = Fleet(n=4, sites=2, trials=100)
    r = f.compare(
        lambda i, p: "skip" if i == 0 else True,
        mismatches={f.stations[1].id: ["control rate 50 Hz, the template's is 30 Hz"]},
    )
    assert r.flagged == ["t-02"] and r.sites[0].n == 0
    assert r.sites[0].notes and "not compared" in r.sites[0].notes[0]
    assert any("site-1" in x and "not compared" in x for x in r.reasons)


def test_a_site_whose_one_compared_station_is_worse_is_a_site_problem():
    # site-1: t-02 is off the template, so t-01 is the only station of site-1 that can be compared
    f = Fleet(n=4, sites=2, trials=100)
    r = f.compare(lambda i, p: i != 0, mismatches={f.stations[1].id: ["control rate 50 Hz, the template's is 30 Hz"]})
    assert r.flagged == ["t-02"] and r.diagnosis == "site+station"
    assert r.sites[0].flag == "worse" and "one station compared here (t-01)" in r.sites[0].notes[0]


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


@pytest.mark.parametrize(
    "kw", [{"level": float("nan")}, {"alpha": 0}, {"alpha": True}, {"target": 1.5}, {"min_effect": float("inf")}]
)
def test_bad_settings_are_refused(kw):
    with pytest.raises(ResultError):
        Fleet(n=3, sites=1, trials=2).compare(baseline, **kw)


def test_trials_that_break_the_plan_are_refused():
    f = Fleet(n=3, sites=1, trials=2)
    good = f.trials(baseline)
    other = Fleet(n=3, sites=1, trials=2)

    def trial(**kw):
        base = {
            "workspace_id": WS,
            "plan_id": f.plan.id,
            "index": 0,
            "checkpoint_id": f.ck,
            "station_id": f.stations[0].id,
            "initial_condition": good[0].initial_condition,
            "success": True,
        }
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
    two = TrialPlan(
        workspace_id=WS,
        task_id=f.plan.task_id,
        task_version=1,
        checkpoint_ids=(f.ck, new_id("ck")),
        trials=[s.model_dump() for s in f.plan.trials],
    )
    with pytest.raises(ResultError, match="one checkpoint"):
        check_fleet_plan(two)
    with pytest.raises(ResultError, match="not given"):
        compare_fleet(f.plan, [], f.stations[:2], f.sites)


# ---------------------------------------------------------------- round 2: sites first, every fleet shape
#
# The rule: a good station is never flagged, and a problem of a whole site is diagnosed as the site's. Good stations
# run the baseline (11 of 20 seeds, shifted per station so good stations agree in rate, not seed by seed), bad
# stations never succeed.


def shifted(i, p):
    return baseline(0, p + 3 * i)


def test_a_good_site_next_to_a_bad_one_flags_no_station():
    # round 2 (Codex): two good stations at site-1, three bad at site-2. Site-1 had too few stations for a site
    # comparison, so the fleet comparison alone called t-01 and t-02 "better" and the diagnosis "station".
    r = Fleet(n=5, sites=2, trials=100).compare(lambda i, p: i < 2)
    assert r.flagged == [] and r.diagnosis == "site"
    assert [s.flag for s in r.sites] == [None, "worse"]
    assert all(s.flag is None for s in r.stations)
    # the good stations are compared only with each other, never with the bad site
    assert r.stations[0].fleet_test.rest == ("t-02",)
    assert any("site site-2 is worse than the rest of the fleet" in x for x in r.reasons)


def _site_ranges(sizes):
    out, start = [], 0
    for size in sizes:
        out.append(range(start, start + size))
        start += size
    return out


def _shapes():
    """``(sizes, bad station indexes)``: 1 to 3 sites of 1 to 4 stations (and some uneven ones), each good, with one
    bad station, all bad, a whole site bad, two sites bad, and a whole site bad plus one more station."""
    seen = []
    uniform = [(per,) * k for k in (1, 2, 3) for per in (1, 2, 3, 4)]
    uneven = [(2, 3), (3, 2), (2, 1), (1, 2), (3, 1), (4, 1), (2, 2, 1), (4, 3, 3)]
    for sizes in uniform + uneven:
        n = sum(sizes)
        if n < 2:
            continue
        ranges = _site_ranges(sizes)
        cases = [set(), {0}, {n - 1}, set(range(n)), set(ranges[0]), set(ranges[-1])]
        if len(sizes) > 2:
            cases.append(set(ranges[0]) | set(ranges[1]))
        if len(sizes) > 1 and sizes[-1] > 2:
            cases.append(set(ranges[0]) | {n - 1})
        for bad in cases:
            if (sizes, bad) not in seen:
                seen.append((sizes, bad))
    return seen


def _expected(sizes, bad, target=None):
    """``(station flags, site flags, diagnosis)`` the rule asks for, at enough trials (a target, if given, between
    the bad stations' rate and the good ones')."""
    n = sum(sizes)
    if not bad or len(bad) == n:
        return {}, {}, "consistent"
    if n == 2:  # the whole fleet is two stations that differ: the comparison cannot say which
        return {0: "differs", 1: "differs"}, {}, "station"
    ranges = _site_ranges(sizes)
    whole = [s for s, rg in enumerate(ranges) if all(i in bad for i in rg)] if len(sizes) > 1 else []
    stations = {i: "worse" for i in bad if not any(i in ranges[s] for s in whole)}
    if len(_two_left(sizes, bad)) == 2 and target is None:
        stations = {}  # round 3: two left once the bad sites are set aside are never told apart by their difference
    sites = {s: "worse" for s in whole}
    return stations, sites, ("site+station" if stations and sites else "station" if stations else "site")


def _two_left(sizes, bad):
    """The stations left once every wholly bad site is set aside, in a fleet of several sites and more than two
    stations (otherwise every station)."""
    ranges = _site_ranges(sizes)
    if len(sizes) < 2 or sum(sizes) < 3 or len(bad) == sum(sizes):
        return list(range(sum(sizes)))
    whole = [rg for rg in ranges if all(i in bad for i in rg)]
    return [i for i in range(sum(sizes)) if not any(i in rg for rg in whole)]


def _label(shape):
    sizes, bad = shape
    return "+".join(map(str, sizes)) + "-bad-" + ("".join(str(i + 1) for i in sorted(bad)) or "none")


@pytest.mark.parametrize("shape", _shapes(), ids=_label)
def test_every_fleet_shape_flags_only_bad_stations_and_whole_bad_sites(shape):
    sizes, bad = shape
    want_st, want_si, want_diag = _expected(sizes, bad)
    for trials in (100, 20):
        r = Fleet(sizes=sizes, trials=trials).compare(lambda i, p: False if i in bad else shifted(i, p))
        got_st = {i: s.flag for i, s in enumerate(r.stations) if s.flag}
        got_si = {i: s.flag for i, s in enumerate(r.sites) if s.flag}
        assert got_st == want_st and got_si == want_si, (trials, r.text())
        assert r.diagnosis == want_diag or (
            want_diag == "consistent" and trials == 20 and r.diagnosis == "inconclusive"
        ), (trials, r.text())


def test_a_single_station_fleet_is_refused():
    with pytest.raises(ResultError, match="two or more stations"):
        Fleet(sizes=(1,), trials=5).compare(baseline)


@pytest.mark.parametrize(
    "shape",
    [
        ((2, 3), {2, 3, 4}),
        ((3, 2), {0, 1, 2}),
        ((4,), {0, 1}),
        ((2, 2, 2), {0, 1, 2, 3}),
        ((2, 1), {2}),
        ((2, 2), {0, 1}),
        ((3,), {0, 1}),
        ((2, 2), {0, 1, 2}),
        ((1, 3, 1), {1, 2, 3, 4}),
    ],
    ids=_label,
)
def test_noisy_fleets_never_flag_good_stations_or_a_bad_site_as_stations(shape):
    # random outcomes, good stations at 0.55, bad ones at 0.15, 20 trials: on 96b452a these flagged a good station
    # (or the stations of a bad site) in 18 to 84 of every 100 runs; what is left is the stated false-flag rate
    import random

    sizes, bad = shape
    rng = random.Random(7)
    f = Fleet(sizes=sizes, trials=20)
    whole = [rg for rg in _site_ranges(sizes) if all(i in bad for i in rg)] if len(sizes) > 1 else []
    wrong = 0
    for _ in range(100):
        r = f.compare(lambda i, p, draws={}: draws.setdefault((i, p), rng.random() < (0.15 if i in bad else 0.55)))
        flags = [s.flag for s in r.stations]
        wrong += any(flags[i] for i in range(len(flags)) if i not in bad) or any(
            flags[i] == "worse" for rg in whole for i in rg
        )
    assert wrong <= 3


def test_a_station_is_not_flagged_by_what_one_other_site_alone_makes():
    # site-1 runs at 0.9, t-04 at site-2 is broken, the other four stations run at 0.55. Against the whole fleet the
    # 0.55 stations look worse, but only because of site-1: without it they match. Only t-04 is flagged.
    def outcome(i, p):
        return p % 10 != 0 if i < 3 else (False if i == 3 else shifted(i, p))

    r = Fleet(sizes=(3, 3, 2), trials=100).compare(outcome)
    assert r.flagged == ["t-04"] and r.diagnosis == "station"
    t07 = r.stations[6]
    assert t07.fleet_test.direction == "worse" and t07.flag is None
    assert any(c.vs == "fleet without site-1" and c.direction is None for c in t07.checks)
    assert any("t-07: worse than the rest of the fleet, but not fleet without site-1" in x for x in r.reasons)
    # and no site is flagged for site-1 being better; site-1 is noted, never flagged
    assert [s.flag for s in r.sites] == [None, None, None]
    assert any("site site-1 is better than the other sites" in x for x in r.reasons)


def test_a_higher_rate_is_noted_never_flagged():
    # one site of four, two stations at 0.15 and two at 0.55: on 96b452a a good station was flagged "better" when the
    # bad ones were not singled out
    r = Fleet(sizes=(4,), trials=100).compare(lambda i, p: (p % 20 < 3) if i < 2 else shifted(i, p))
    assert all(s.flag in (None, "worse") for s in r.stations)
    assert all(r.stations[i].flag is None for i in (2, 3))
    r = Fleet(sizes=(4,), trials=100).compare(lambda i, p: (p % 10 != 0) if i == 0 else shifted(i, p))
    assert r.flagged == [] and r.diagnosis == "inconclusive"
    assert any("t-01 is better than the rest" in x and "never flagged" in x for x in r.reasons)


def test_a_bad_site_and_a_bad_station_elsewhere_are_both_said():
    r = Fleet(sizes=(3, 3), trials=60).compare(lambda i, p: False if i in (0, 1, 2, 5) else shifted(i, p))
    assert r.diagnosis == "site+station" and r.flagged == ["t-06"]
    assert [s.flag for s in r.sites] == ["worse", None]
    assert r.stations[5].fleet_test.rest == ("t-04", "t-05")  # site-1 is left out of every station's rest


def test_a_site_problem_stands_with_trials_pending():
    r = Fleet(n=5, sites=2, trials=100).compare(lambda i, p: None if (i == 0 and p == 0) else i < 2)
    assert r.diagnosis == "site" and r.flagged == [] and r.fleet.pending == 1


# ---------------------------------------------------------------- round 3: two stations left once others are set aside
#
# ``differs`` is only for a fleet of two stations. Two stations left because others were set aside (a site problem,
# stations found worse, off the template, no judged trial) are never told apart by their own difference: with a
# target, the one shown below it while the other is not is worse; without one, neither is flagged.


def test_a_good_station_left_with_one_other_is_never_flagged():
    # round 3 (Codex): t-01 at 0, t-02 at 0.15 (site-1), t-03 at 0.55 alone at site-2. Once t-01 was found worse,
    # t-02 and t-03 were both flagged "differs", the good t-03 with them.
    r = Fleet(sizes=(2, 1), trials=100).compare(lambda i, p: (p * 37 + 3 * i) % 100 < (0, 15, 55)[i])
    assert r.flagged == ["t-01"] and r.diagnosis == "station"
    assert r.stations[2].flag is None and r.stations[1].flag is None
    assert any(
        "t-02 and t-03 differ" in x and "t-01 (worse) set aside" in x and "cannot say which" in x for x in r.reasons
    )
    assert "inconclusive" in r.stations[2].notes[-1]


def test_two_stations_left_beside_a_bad_site_are_judged_by_the_target_only():
    # round 3 (live lane): site-1 is all bad, t-03 is bad too, t-04 is good. Both were "differs", diagnosis
    # site+station, and the same with a target of 0.5 that t-04 meets.
    f = Fleet(sizes=(2, 2), trials=100)
    outcome = lambda i, p: False if i < 3 else shifted(i, p)  # noqa: E731
    r = f.compare(outcome)
    assert r.flagged == [] and r.diagnosis == "site" and [s.flag for s in r.sites] == ["worse", None]
    assert any(
        "t-03 and t-04 differ" in x
        and "site site-1 (a site problem) set aside" in x
        and "inconclusive" in x
        and "give a target" in x
        for x in r.reasons
    )
    r = f.compare(outcome, target=0.5)
    assert r.flagged == ["t-03"] and r.stations[2].flag == "worse" and r.diagnosis == "site+station"
    assert any(x.startswith("t-03 is below the target 0.500 and t-04 is not") for x in r.reasons)
    # a target both are below says nothing about which is off: the policy may be
    r = f.compare(outcome, target=0.9)
    assert r.flagged == [] and r.diagnosis == "site"
    assert any("does not tell them apart either" in x for x in r.reasons)
    # one site of two and one alone that is bad: the two left at site-1 differ, neither is flagged
    r = Fleet(sizes=(2, 1), trials=100).compare(lambda i, p: False if i in (0, 2) else shifted(i, p))
    assert r.flagged == [] and r.diagnosis == "site" and [s.flag for s in r.sites] == [None, "worse"]


def test_two_stations_left_beside_an_off_template_one_are_not_told_apart():
    f = Fleet(sizes=(3,), trials=100)
    r = f.compare(
        lambda i, p: False if i == 1 else shifted(i, p),
        mismatches={f.stations[0].id: ["control rate 50 Hz, the template's is 30 Hz"]},
    )
    assert r.flagged == ["t-01"] and r.stations[1].flag is None and r.stations[2].flag is None
    assert r.diagnosis == "station"  # the mismatch, never a difference of the two left
    assert any("t-02 and t-03 differ" in x and "t-01 (off the template) set aside" in x for x in r.reasons)
    # a station with no judged trial is set aside too: nothing is flagged, the run is incomplete
    r = f.compare(lambda i, p: "skip" if i == 0 else (False if i == 1 else shifted(i, p)))
    assert r.flagged == [] and r.diagnosis == "incomplete"
    assert any("t-01 (no judged trial) set aside" in x for x in r.reasons)
    # three stations left beside a bad site: a bad one among them is still found
    r = Fleet(sizes=(1, 1, 2), trials=100).compare(lambda i, p: False if i in (0, 2) else shifted(i, p))
    assert r.flagged == ["t-03"] and r.diagnosis == "site+station"


def _two_left_shapes():
    """Every fleet of 2 or 3 sites of 1 to 4 stations, by the count of bad stations at each site, where two stations
    are left once the wholly bad sites are set aside: 124 shapes, the 56 that flagged a good station among them."""
    import itertools

    out = []
    for k in (2, 3):
        for sizes in itertools.product(range(1, 5), repeat=k):
            ranges = _site_ranges(sizes)
            for counts in itertools.product(*[range(z + 1) for z in sizes]):
                bad = {i for rg, c in zip(ranges, counts) for i in list(rg)[:c]}
                if sum(sizes) > 2 and len(bad) < sum(sizes) and len(_two_left(sizes, bad)) == 2:
                    out.append((sizes, bad))
    return out


def test_the_two_left_sweep_holds_every_shape_that_flagged_a_good_station():
    shapes = _two_left_shapes()
    assert len(shapes) == 124
    assert sum(sum(i in bad for i in _two_left(sizes, bad)) == 1 for sizes, bad in shapes) == 56
    for shape in [((2, 2), {0, 1, 2}), ((2, 1), {0, 2}), ((1, 2), {0, 1}), ((4, 4, 2), {*range(9)})]:
        assert shape in shapes


@pytest.mark.parametrize("shape", _two_left_shapes(), ids=_label)
def test_two_stations_left_once_bad_sites_are_set_aside_never_flag_a_good_one(shape):
    sizes, bad = shape
    f = Fleet(sizes=sizes, trials=100)
    left = _two_left(sizes, bad)
    for target in (None, 0.5):
        want_st, want_si, want_diag = _expected(sizes, bad, target)
        r = f.compare(lambda i, p: False if i in bad else shifted(i, p), target=target)
        got_st = {i: s.flag for i, s in enumerate(r.stations) if s.flag}
        got_si = {i: s.flag for i, s in enumerate(r.sites) if s.flag}
        assert got_st == want_st and got_si == want_si and r.diagnosis == want_diag, (target, r.text())
        assert all(r.stations[i].flag is None for i in left if i not in bad)
        if sum(i in bad for i in left) == 1 and target is None:
            assert any("cannot say which is off" in x and "set aside" in x for x in r.reasons), r.text()
