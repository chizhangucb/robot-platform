# 0020. A trial's judge comes from the record of its outcome; a judge is its adapter and config

Status: accepted (C09 round 2, CHI-943)

## Context

C09's rule is that a judge's verdicts count only after validation, on every path. Round 1 put the check in `compare()`, reading the standing of the plan's judge and each trial's own `judge_id`. Round 2 review showed both are what the trial says, not what happened:

- An unvalidated judge's outcomes were in the index with its `judge_id` label, and trials carrying those outcomes with no `judge_id` counted as the simulator's own (25 pairs).
- Separation between validation and scoring sessions was kept per judge record id. A judge recreated with the same adapter and config (a new id, or a new name) lost the old record's validation sessions and could score them (25 pairs).

ADR 0007 keeps outcomes out of the raw file: they live in index labels, and the station writes its own outcome as an unnamed label after indexing (`rplat run` records no `outcome_evidence` in the file; collect does).

## Decision

- **Who scored a trial is read from the record of its outcome** (`rplat.eval.provenance.outcome_sources`), for every judged trial that names an episode. The trial's outcome must equal the recorded one, and:
  - a judge's recorded verdict needs that judge's standing, whatever the trial or plan names; a trial or plan naming another judge is refused;
  - a person's label (`member_id`, no judge named on the episode) counts only through a person judge the trial names;
  - the simulator's own record (the file's `outcome_evidence`, or an unnamed label that agrees with it, or the only unnamed label when the file has none) counts as it is, or through a ground truth judge the trial names;
  - anything else is refused by name: not in the index, no recorded outcome, a judge named on the episode whose verdict is not the latest outcome, an unnamed label over a judge's verdict, an unnamed label that contradicts the file, more than one judge on the latest outcome, an episode of another workspace.
- **A judge's verdict has a record behind it**, as a licence decision does (ADR 0016). `judge_validation.record_verdict` writes a `judge_verdict` event in the meta store first (its id derived from episode, outcome, judge and time; it holds the judge's config and adapter code digests then), then the outcome and `judge_id` labels at the same time. A judge label with no such record (written with `Index.set_outcome`, by hand) is not a verdict. A verdict made before the judge's config or adapter code changed was made by another judge config and never counts, even after the judge is validated again.
- **A judged trial that names no episode** has no outcome in the index. Naming a judge, it stands on that judge's standing, which only a reference (ground truth, person) passes without an episode. Naming no judge, it is refused, except a planner's refused plan: a failure counted from the cell's `planner_refusal` record of that trial, never from the trial (amended by CHI-1176; ADR 0021, item 11).
- **A judge is its adapter, kind and config** (`judge_digest`), not its record id, name or adapter code version. The config digested is the adapter's normalized one (`normalized_config`: its full parameter set, defaults filled in, numbers as floats), so `{}`, the defaults spelled out and `2` for `2.0` are one judge; a config key the adapter does not have is refused when the judge is built, never ignored. Separation uses every judge record that is the same judge now, or whose stored report or `judge_validation` event was made with the same config (`same_judge`): every session any of them was validated on is a validation session of each, and every session any of them scored is refused for validating each. A record's own history counts whatever its config was then. A stored report whose digest does not match still adds its sessions: a session read only adds.
- **Stored decisions are shown and used with their standing now.** `advise` with no plan reads the comparison's own plan, trials and settings (no store: refused). `validate_comparison` with no trials reads the stored ones. The comparison and round screens and API show `standing` (counts, or the reason it lost standing) next to every decision (`compare.comparison_standing`), and a promotion that names a comparison is refused when it does not stand.

## Consequences

- Production rounds and regression checks are unchanged in what they count: their trials name episodes the station indexed with its own outcome. Round and regression check now pass the index to `compare`.
- Scoring with a non-reference judge needs its verdicts written through `record_verdict`. No production path scores with one yet; the tests and probes do.
- Still trusted, named in the follow-ups: a trial naming a reference judge and no episode is taken on the trial's word; an unnamed outcome label is the station's own when the file records none (`rplat run`); a person label's `member_id` is not checked against the member store; `record_verdict` takes its outcome from the caller and does not run the judge to check it.
