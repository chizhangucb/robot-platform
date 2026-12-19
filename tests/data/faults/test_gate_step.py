"""The integrity gate as a pipeline step, and the link from a skipped check to a clean comparison."""

from gate_faults import build

from rplat import slots
from rplat.data.gate import gate_session, trials_with_exceptions
from rplat.eval.compare import compare
from rplat.eval.plan import build_plan
from rplat.schema import CheckException, Episode, InitialCondition, Trial, new_id


def episode(ws, ses, sta, ep_id, index):
    return Episode(id=ep_id, workspace_id=ws, session_id=ses, station_id=sta, index=index, num_frames=90, source="sim")


def test_the_step_drops_only_the_failed_episode(tmp_path):
    path, (ep1, ep2) = build(tmp_path / "bad.mcap", "frozen_camera")
    r = gate_session(path)
    eps = [
        episode(r.workspace_id, r.session_id, r.station_id, ep1, 0),
        episode(r.workspace_id, r.session_id, r.station_id, ep2, 1),
    ]
    out = slots.create("pipeline_step", "integrity").run(eps, {"sessions": {r.session_id: str(path)}})
    assert out.kept == (ep2,) and set(out.dropped) == {ep1}
    assert "repeated_frames" in out.dropped[ep1] and "/camera/cam_top" in out.dropped[ep1]


def test_the_step_drops_a_session_it_cannot_check_and_an_invalid_episode(tmp_path):
    path, (ep1, ep2) = build(tmp_path / "ok.mcap")
    r = gate_session(path)
    a = episode(r.workspace_id, r.session_id, r.station_id, ep1, 0)
    b = episode(r.workspace_id, r.session_id, r.station_id, ep2, 1).model_copy(update={"validity_flags": ("invalid",)})
    c = episode(r.workspace_id, new_id("ses"), r.station_id, new_id("ep"), 0)
    out = slots.create("pipeline_step", "integrity").run([a, b, c], {"sessions": {r.session_id: str(path)}})
    assert out.kept == (a.id,)
    assert out.dropped[b.id] == "flagged invalid" and "no raw file" in out.dropped[c.id]


def test_an_excepted_session_goes_on_and_is_listed(tmp_path):
    path, (ep1, ep2) = build(tmp_path / "bad.mcap", "stale_camera")
    r = gate_session(path)
    exc = exc_for(r, "frame_age", session_id=r.session_id)
    eps = [episode(r.workspace_id, r.session_id, r.station_id, e, i) for i, e in enumerate((ep1, ep2))]
    step = slots.create("pipeline_step", "integrity")
    assert step.run(eps, {"sessions": {r.session_id: str(path)}}).kept == ()
    out = step.run(eps, {"sessions": {r.session_id: str(path)}, "exceptions": [exc]})
    assert out.kept == (ep1, ep2) and out.artifacts["excepted"] == {ep1: (exc.id,), ep2: (exc.id,)}


# ---- an exception excludes the trials it covered from clean comparisons


class World:
    def __init__(self, ws=None):
        from rplat.adapters.meta.fake import FakeMetaStore
        from rplat.schema import Judge

        self.ws, self.task, self.station = ws or new_id("ws"), new_id("task"), new_id("sta")
        self.meta = FakeMetaStore()  # a real, stored judge: sim truth is a reference, its verdicts count as they are
        self.judge = self.meta.put(
            Judge(workspace_id=self.ws, name="sim_truth", kind="ground_truth", adapter="sim_truth")
        ).id
        self.a, self.b = new_id("ck"), new_id("ck")

    def plan(self, n):
        ics = [InitialCondition(arm_start={"follower": [0.01 * i] * 6}, seed=i) for i in range(n)]
        return build_plan(
            workspace_id=self.ws,
            task_id=self.task,
            task_version=1,
            station_id=self.station,
            initial_conditions=ics,
            checkpoint_ids=[self.a, self.b],
            judge_id=self.judge,
        )

    def trials(self, plan, episodes):
        return [
            Trial(
                workspace_id=self.ws,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=s.contender == self.b,
                judge_id=plan.judge_id,
                episode_id=episodes.get(s.index),
            )
            for s in plan.trials
        ]


def exc_for(report, check, **scope):
    return CheckException(workspace_id=report.workspace_id, check=check, skipped_by=new_id("mem"), reason="x", **scope)


def test_a_gate_exception_leaves_its_trials_out_of_a_clean_comparison(tmp_path):
    from rplat.data.index import Index
    from rplat.eval.judge_validation import record_verdict
    from rplat.schema import Judge

    path, (e1, e2) = build(tmp_path / "bad.mcap", "stale_camera")
    bad = gate_session(path)
    w = World(bad.workspace_id)
    plan = w.plan(10)
    trials = w.trials(plan, {0: e1, 1: e2})  # trials 0 and 1 are pair 0
    idx = Index(tmp_path / "index")  # who recorded a linked trial's outcome is read from the index (C09)
    idx.ingest(path)
    for t in trials[:2]:
        record_verdict(w.meta, idx, w.meta.get(Judge, w.judge), t.episode_id, "success" if t.success else "failure")
    clean = compare(plan, trials, w.a, w.b, meta=w.meta, index=idx)
    assert clean.pairs.n == 10 and clean.pairs_excluded == 0
    exc = exc_for(bad, "frame_age", session_id=bad.session_id)
    report = gate_session(path, exceptions=[exc])
    linked = trials_with_exceptions(trials, [exc], {bad.session_id: report}, {e1: bad.session_id, e2: bad.session_id})
    assert [t.index for t in linked if t.exception_ids] == [0, 1] and linked[0].exception_ids == (exc.id,)
    r = compare(plan, linked, w.a, w.b, meta=w.meta, index=idx)
    assert r.pairs.n == 9 and r.pairs_excluded == 1
    assert set(r.comparison.excluded_trial_ids) == {linked[0].id, linked[1].id}


def test_the_link_matches_on_check_and_scope(tmp_path):
    path, (e1, e2) = build(tmp_path / "bad.mcap", "stale_camera")
    bad = gate_session(path)
    w = World()
    trials = w.trials(w.plan(4), {0: e1, 1: e2})
    sessions = {e1: bad.session_id, e2: bad.session_id}

    def linked(*excs):
        report = gate_session(path, exceptions=excs)
        return [
            t.index for t in trials_with_exceptions(trials, excs, {bad.session_id: report}, sessions) if t.exception_ids
        ]

    assert linked(exc_for(bad, "frame_age", episode_id=e1)) == [0]  # one episode: one trial
    assert linked(exc_for(bad, "warm_up", session_id=bad.session_id)) == []  # a check that passed
    assert linked(exc_for(bad, "frame_age", session_id=new_id("ses"))) == []  # another session
    assert linked(exc_for(bad, "frame_age", station_id=bad.station_id)) == []  # a station scope has no end
    assert linked(exc_for(bad, "frame_age", episode_id=new_id("ep"))) == []  # an episode not in this session
    assert linked(exc_for(bad, "frame_age", trial_id=trials[3].id)) == [3]  # a trial names itself
