# Policy futures, history and planner trials, added before the freeze

The first review of F11 read phases A to C against the contracts about to freeze (ADR 0010) and found two that later PRs would have to break. Both are added now, optional and minimal, as schema version 2 and slots version 2. The second review added schema version 3 (below). System 0 is unchanged and stays at version 1.

## Policy: predicted futures, language, history (B01)

- `ActionChunk` gains `predicted_states` (a `PredictedStates`: names, horizon, dt, data, the ADR 0007 message layout) and `predicted_frames` (each a `PredictedFrame`: camera role, offset, format, bytes). Both default to empty. The station writes them to the raw file under the policy call's id; `PolicyCall.predicted_topics` names the topics that hold them, so they are stored with the episode and found from the index.
- `ObservationPart.history` (default 1) is how many samples of that input one call reads, oldest first. Above 1 the array is `(history, *shape)`, and `check_input` refuses anything else.
- `Policy` capabilities gain `predicted_futures` and `history`. `language` already existed. Each has a conformance section, so none is flag only: a policy that declares `predicted_futures` returns futures, one that does not returns none; a policy that declares `history` has a part above 1 and reads its older samples. `policy:fake_futures` runs both sections today.

## Trials: a checkpoint or a planner config (C06)

C06 says switching planner is config plus a comparison, but a trial could only run a checkpoint.

- New write-once record `PlannerConfig` (prefix `plc`): task, planner adapter, version, settings, and the skill checkpoints it may call.
- `TrialSpec` and `Trial` run exactly one of `checkpoint_id` and `planner_config_id` (`contender` gives whichever is set). `TrialPlan` lists `checkpoint_ids` and `planner_config_ids`, at least one in total. `Comparison.baseline_id` and `candidate_id` take either kind. `Episode` gains a frozen `planner_config_id` for an episode a planner ran.
- A planner that calls a learned skill stays one contender: the skill checkpoints live inside its config, so a comparison is always one id against another.

## Also added

- `Comparison.twin_id`: the validity scope of a sim verdict (B08), so a verdict above the twin's fidelity level can be refused.
- `Checkpoint`: a checkpoint trained on a dataset revision states its norm stats id. Behaviour only, in the validator.

## Schema version 3 (second review, same PR)

- `PredictedFrame.dt` (optional): seconds per offset, as in ADR 0007's `PredictedFrame`; `None` means the chunk's dt.
- `ObservationPart.history_dt` (optional): seconds between history samples; `None` means one control period, the checkpoint's execution dt. Sample spacing lives with the part that has the history, not in `ExecutionSettings.extra`.
- `Episode`: an episode in a trial plan runs exactly one of `checkpoint_id` and `planner_config_id`; any episode names at most one. Validator only.
- ADR 0007's `episode_start` event carries the planner config id next to the checkpoint id, so A01 rebuilds `Episode.planner_config_id` from the raw file. No session file has been written yet, so `format_version` stays 1.

## Considered Options

- A free-form "contender" string on trials: no record to check or walk lineage to.
- A trial naming both a planner config and a checkpoint: two ids per side would make every comparison a pair of pairs.
- Wait for B01 and C06 to add these: both would change frozen required fields under ten running lanes.
