"""Lesson (PLAN.md section 6, Exceptions): a skipped check is a structured record with who and why, and it excludes
the run from clean comparisons. A skipped changeover step is one: a ``CheckException`` on the station, and the
station runs no line cycle until the step is done."""

from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.fleet import changeover as c
from rplat.schema import CheckException, Station, Task
from rplat.schema.ids import new_id

WS = "ws_000000000000000a"


def test_a_skipped_changeover_step_is_a_record_with_who_and_why_and_blocks(tmp_path):
    meta = SQLiteStore(str(tmp_path / "meta.sqlite"))
    sid = meta.put(Station(workspace_id=WS, name="sim6")).id
    task = meta.put(Task(workspace_id=WS, key="t", name="t", success_criteria="t")).id
    who = new_id("mem")
    c.start(meta, WS, sid, task, who)
    c.mark_done(meta, WS, sid, c.CHECKLIST[0].name, who)
    co = c.skip(meta, WS, sid, c.CHECKLIST[1].name, who, "clamp will not open")
    (exc,) = meta.all(CheckException)
    assert exc.id in co.exception_ids and exc.skipped_by == who and exc.reason == "clamp will not open"
    assert exc.excludes_from_clean_comparisons
    assert c.gate_problems(meta, WS, sid, task), "a skipped step must block the line"
