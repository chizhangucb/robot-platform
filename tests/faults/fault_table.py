"""The v2 fault-injection pass (plan C13): every seeded fault the platform knows, the one check meant to catch it,
and the tests that seed it and assert that check caught it by name (not merely that something failed).

A row's ``check`` is a dotted path to the code that catches the fault; ``tests/faults/test_v2_fault_pass.py`` imports
every one and collects every test id, so the table cannot name a check or a test that is not there. CI runs every
listed test: those marked ``slow`` (docs/status.md tags them nightly) in the nightly workflow, the rest on every pull
request. ``mutations.py`` proves each row's check is the one that catches its fault: it removes the check (with its
``also``) and runs the row's tests, which must then fail. The whole pass on its own, with any skipped test counted
as a failure:

    uv run python tests/faults/fault_table.py run

``FINDINGS`` are faults no check catches. They are reported, not hidden: docs/status.md lists them, and the pass test
fails if a finding is dropped from this table without a check taking its place.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Fault:
    area: str
    fault: str  # what is seeded
    check: str  # the dotted path of the code that catches it
    tests: tuple[str, ...]  # pytest node ids that seed it and assert this check caught it
    #: more checks that catch the same fault on their own (defense in depth): the tests fail only with all of them
    #: gone, so each is named, and the mutation pass (``mutations.py``) removes them together
    also: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finding:
    area: str
    fault: str
    what_happens: str
    evidence: str  # a test id that shows what happens today


GATE = "tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other"
FENCE = (
    "tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason"
)

FAULTS: tuple[Fault, ...] = (
    # A02 integrity gate: each seeded fault fails its own check and no other
    Fault("data", "camera registered, never delivers", "rplat.data.gate._stream_rate", (f"{GATE}[dead_camera]",)),
    Fault("data", "camera at a third of its rate", "rplat.data.gate._stream_rate", (f"{GATE}[slow_camera]",)),
    Fault("data", "camera repeats one frame", "rplat.data.gate._repeated", (f"{GATE}[frozen_camera]",)),
    Fault("data", "camera frames written 250 ms late", "rplat.data.gate._frame_age", (f"{GATE}[stale_camera]",)),
    Fault("data", "joint samples with no positions", "rplat.data.gate._missing", (f"{GATE}[empty_joint_values]",)),
    Fault("data", "camera frames with no data", "rplat.data.gate._missing", (f"{GATE}[empty_camera_frames]",)),
    Fault("data", "two joint samples out of order", "rplat.data.gate._order", (f"{GATE}[reordered_joint]",)),
    Fault("data", "camera starts 1.5 s into the episode", "rplat.data.gate._warm_up", (f"{GATE}[late_camera]",)),
    Fault(
        "data",
        "joint frozen while commanded to move",
        "rplat.data.gate._repeated",
        ("tests/data/faults/test_gate_faults.py::test_a_frozen_joint_stream_while_commanded_to_move_fails",),
    ),
    # A03, C05 datasets, exports, retention, rights
    Fault(
        "data",
        "held-out episode in a training revision",
        "rplat.data.revision.check_revision",
        (
            "tests/data/test_dataset_loader.py::test_the_view_refuses_a_revision_with_a_held_out_episode",
            "tests/data/test_export.py::test_a_held_out_episode_is_refused",
        ),
    ),
    Fault(
        "data",
        "stats from another dataset",
        "rplat.data.stats.verify_stats",
        (
            "tests/lessons/datasets/test_stats_from_another_dataset_are_refused_at_use.py::"
            "test_stats_follow_their_revision_and_stale_ones_are_refused",
        ),
    ),
    Fault(
        "data",
        "export of an episode not allowed to export",
        "rplat.data.export.base._export_decision",
        (
            "tests/data/test_export.py::test_an_episode_that_does_not_allow_the_format_refuses_the_whole_job",
            "tests/e2e/test_v2.py::test_the_recorded_sessions_export_as_lerobot_and_load_frame_for_frame",
        ),
    ),
    Fault(
        "data",
        "raw file changed after it was indexed, at export",
        "rplat.data.revision.Datasets.raw_problem",
        (
            "tests/faults/test_v2_seeded_faults.py::test_a_raw_file_changed_after_indexing_is_refused_at_export_by_its_hash",
        ),
    ),
    Fault(
        "data",
        "raw file changed after it was indexed, at sync",
        "rplat.store.sync.Syncer._push_blob",
        ("tests/store/test_sync.py::test_a_session_file_changed_after_indexing_is_refused_and_its_session_waits",),
    ),
    Fault(
        "data",
        "a gap in an episode's timestamps (split, never squashed)",
        "rplat.data.export.base.split_at_gaps",
        ("tests/data/test_export.py::test_an_episode_with_a_gap_is_split_and_the_mapping_is_recorded",),
    ),
    Fault(
        "data",
        "timestamps drift from the rate inside a piece",
        "rplat.data.export.base.split_at_gaps",
        ("tests/data/test_export.py::test_timestamps_that_drift_from_the_rate_inside_a_piece_are_refused",),
    ),
    Fault(
        "data",
        "imported data with no clear licence",
        "rplat.data.rights.marks_problem",
        ("tests/data/test_lerobot_import.py::test_no_clear_licence_is_unknown_and_never_exportable",),
    ),
    Fault(
        "data",
        "retention would delete a raw session still referenced",
        "rplat.data.retention.dependents",
        ("tests/data/test_retention.py::test_every_kind_of_dependent_protects_its_session",),
    ),
    Fault(
        "data",
        "a write to a sealed session file",
        "rplat.data.session.SessionWriter._check_open",
        ("tests/data/test_session.py::test_a_sealed_file_refuses_writes_and_cannot_be_opened_again",),
    ),
    Fault(
        "data",
        "a record with no workspace",
        "rplat.schema.base.Scoped",
        ("tests/schema/test_schema_records.py::test_record_without_workspace_is_refused",),
    ),
    Fault(
        "data",
        "a write past the storage cap",
        "rplat.adapters.meta._ledger.SQLLedger.reserve",
        ("tests/store/test_quota.py::test_write_past_cap_is_refused_before_upload_and_logged",),
    ),
    # F08 System 0 and the station
    Fault(
        "safety",
        "command outside joint limits",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0.py::test_joint_limit_clamps",),
    ),
    Fault(
        "safety",
        "command past the step limit",
        "rplat.safety.system0.System0.command",
        (
            "tests/safety/test_system0.py::test_step_limit_clamps",
            "tests/lessons/motion_safety/test_step_and_velocity_limits_apply_to_model_output.py::"
            "test_a_wild_policy_chunk_is_clamped_on_every_step",
        ),
    ),
    Fault(
        "safety",
        "command past the speed limit",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0.py::test_speed_limit_clamps_on_real_time_between_commands",),
    ),
    Fault(
        "safety",
        "command outside the workspace",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0.py::test_workspace_limit_holds_the_last_applied_pose",),
    ),
    Fault(
        "safety",
        "limits built with no watchdog",
        "rplat.safety.limits.SafetyLimits.__post_init__",
        (
            "tests/safety/test_system0.py::test_removing_the_watchdog_fails_construction",
            "tests/lessons/motion_safety/test_watchdog_is_mandatory.py::test_limits_without_a_watchdog_cannot_be_built",
        ),
    ),
    Fault(
        "safety",
        "the watchdog thread dead while armed",
        "rplat.safety.system0.System0._write_gate",
        ("tests/safety/test_system0.py::test_a_dead_watchdog_stops_motion",),
    ),
    Fault(
        "safety",
        "torque off away from the safe pose",
        "rplat.safety.system0.System0.torque_off",
        (
            "tests/safety/test_system0.py::test_torque_off_only_at_the_verified_safe_pose",
            "tests/lessons/motion_safety/test_torque_off_only_at_a_verified_safe_pose.py::"
            "test_torque_stays_on_away_from_the_safe_pose",
        ),
    ),
    Fault(
        "safety",
        "arm already outside its limits at start",
        "rplat.safety.system0.System0._read_pose",
        ("tests/safety/test_system0.py::test_gate_refuses_an_arm_outside_its_limits",),
    ),
    Fault(
        "safety",
        "control loop hangs (no command in time)",
        "rplat.safety.watchdog.Watchdog._run",
        ("tests/safety/test_system0.py::test_watchdog_trips_on_a_hung_loop",),
    ),
    Fault(
        "safety",
        "force over the limit",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0.py::test_force_over_the_limit_holds_and_sends_nothing",),
    ),
    Fault(
        "safety",
        "malformed command",
        "rplat.safety.system0.System0._as_target",
        ("tests/safety/test_system0.py::test_a_malformed_command_holds_and_sends_nothing",),
    ),
    Fault(
        "safety",
        "arm write fails",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0.py::test_a_failed_write_holds",),
    ),
    Fault(
        "safety",
        "real arm with no start token",
        "rplat.safety.system0.System0.gate_problems",
        (
            "tests/safety/test_system0.py::test_a_real_robot_with_no_start_token_is_refused",
            "tests/adapters/fake_feetech/test_b13_so101_system0.py::"
            "test_the_real_flagged_robot_refuses_motion_with_no_start_token",
        ),
        also=("rplat.safety.system0.System0.start",),
    ),
    Fault(
        "safety",
        "a row past its deadline",
        "rplat.safety.system0.System0.command",
        ("tests/safety/test_system0_deadline.py::test_a_row_at_or_past_its_deadline_is_held",),
    ),
    Fault(
        "safety",
        "stop latch mid-episode",
        "rplat.safety.latch.StopLatch._trip",
        (
            "tests/station/test_station_loop_stops.py::"
            "test_a_stop_latch_mid_episode_records_a_safety_override_frame_and_ends_the_episode",
        ),
    ),
    Fault(
        "station",
        "two cameras swapped",
        "rplat.station.health.check_references",
        (
            "tests/lessons/device_identity/test_a_swapped_camera_is_caught_by_its_serial_and_by_its_picture.py::"
            "test_swapped_cameras_are_blocked_twice_over_naming_both_roles",
            "tests/station/test_station_health.py::test_swapped_cameras_block_by_identity_and_by_reference",
        ),
    ),
    Fault(
        "station",
        "a camera with no reference image",
        "rplat.station.health.check_references",
        ("tests/station/test_station_health.py::test_a_camera_with_no_reference_blocks",),
    ),
    Fault(
        "station",
        "a reference image missing from storage",
        "rplat.station.health.check_references",
        ("tests/station/test_station_health.py::test_a_reference_missing_from_storage_blocks",),
    ),
    Fault(
        "station",
        "device calibration drifted from its file",
        "rplat.station.health.check_calibrations",
        (
            "tests/lessons/calibration/test_a_device_that_drifted_from_its_file_blocks_until_restored.py::"
            "test_drift_blocks_naming_the_arm_and_restore_clears_it",
        ),
    ),
    Fault(
        "station",
        "a register write that does not read back",
        "rplat.adapters.robot._feetech.FeetechBus._transact",
        (
            "tests/lessons/calibration/test_register_writes_are_transactional_and_read_back.py::"
            "test_a_write_that_does_not_read_back_is_rolled_back_and_refused_by_name",
        ),
    ),
    Fault(
        "station",
        "a changed sim asset",
        "rplat.assets.asset_path",
        ("tests/sim/test_sim6_assets.py::test_a_changed_asset_is_refused_naming_both_hashes",),
    ),
    Fault(
        "station",
        "a stale policy chunk",
        "rplat.station.executor.ChunkExecutor.pick",
        (
            "tests/station/test_station_loop.py::"
            "test_a_slow_call_runs_late_rows_and_a_stale_chunk_is_flagged_and_never_executed",
        ),
    ),
    Fault(
        "station",
        "a checkpoint with no latency result for this host",
        "rplat.improve.latency.latency_problem",
        (
            "tests/lessons/checkpoint/test_latency_is_benchmarked_on_the_target_host_before_rollout.py::"
            "test_no_result_no_start_then_a_result_on_this_host_lets_it_start",
        ),
    ),
    Fault(
        "station",
        "arm off its start pose",
        "rplat.station.startpose.StartPose.problems",
        (
            "tests/lessons/start_pose/test_an_arm_off_its_start_pose_does_not_start_an_episode.py::"
            "test_off_the_start_pose_with_auto_home_off_blocks_and_moves_nothing",
        ),
    ),
    Fault(
        "station",
        "network cut to the shared server mid-session",
        "rplat.store.sync.Syncer.push",
        (
            "tests/store/test_sync.py::test_a_network_cut_mid_session_loses_nothing",
            "tests/e2e/test_v1.py::test_a_station_keeps_running_through_a_network_cut_and_then_syncs",
        ),
    ),
    # B04, B05 rescue
    Fault(
        "rescue",
        "arm stuck mid-episode",
        "rplat.rescue.monitors.StuckMonitor.on_tick",
        ("tests/rescue/test_monitors.py::test_a_seeded_stuck_arm_is_caught_within_its_time_bound",),
    ),
    Fault(
        "rescue",
        "a takeover step that times out",
        "rplat.rescue.takeover.Takeover._bound_of",
        (
            "tests/rescue/test_takeover_faults_hold.py::test_a_timeout_is_held_before_it_is_recorded",
            "tests/lessons/takeover/test_every_transition_is_time_bounded_and_names_what_timed_out.py::"
            "test_correcting_times_out_when_the_person_never_hands_back",
        ),
    ),
    # A11, B14, C02 improvement and rollouts
    Fault(
        "improve",
        "promoting a checkpoint with a recorded regression",
        "rplat.improve.promote.promote",
        ("tests/improve/test_chi1024.py::test_re_promoting_a_regressed_default_names_the_regression",),
    ),
    Fault(
        "improve",
        "regression after a promotion",
        "rplat.improve.promote.check_regression",
        ("tests/improve/test_promote.py::test_a_seeded_regression_restores_the_last_good_checkpoint_and_logs_it",),
    ),
    Fault(
        "improve",
        "regression at the rollout canary",
        "rplat.fleet.rollout.advance",
        (
            "tests/fleet/test_rollout.py::test_a_seeded_regression_at_the_canary_stops_the_rollout_and_restores_it",
            "tests/e2e/test_v2.py::test_a_good_checkpoint_reaches_all_ten_then_a_seeded_regression_at_the_canary_rolls_back",
        ),
    ),
    Fault(
        "improve",
        "regression past the canary",
        "rplat.fleet.rollout._rollback",
        (
            "tests/fleet/test_rollout.py::test_a_regression_at_a_later_stage_takes_the_checkpoint_off_every_station_it_reached",
            "tests/e2e/test_v2.py::test_a_regression_past_the_canary_rolls_back_every_station_the_rollout_switched",
        ),
    ),
    Fault(
        "improve",
        "a job's checkpoint mirror that does not verify",
        "rplat.improve.jobs._one_attempt",
        ("tests/improve/test_jobs.py::test_a_mirror_that_does_not_verify_refuses_the_resume_and_costs_nothing",),
    ),
    Fault(
        "improve",
        "a job past the spend cap",
        "rplat.improve.ledger.Ledger._fit_problems",
        ("tests/improve/test_ledger.py::test_a_job_that_would_pass_the_cap_is_refused_and_records_nothing",),
    ),
    Fault(
        "improve",
        "a machine that keeps billing after its job",
        "rplat.improve.jobs.sweep",
        (
            "tests/lessons/training_jobs/test_every_paid_resource_is_tracked_to_termination_and_leftovers_alert.py::"
            "test_a_machine_that_keeps_billing_after_its_job_raises_an_alert_and_keeps_its_estimate",
        ),
    ),
    # C01 fleet, C03 line
    Fault(
        "fleet",
        "one station's policy replies arrive late",
        "rplat.fleet.compare.compare_fleet",
        (
            "tests/fleet/test_fleet_compare.py::test_a_seeded_bad_station_stands_out",
            "tests/e2e/test_v2.py::test_ten_stations_across_two_sites_from_one_template_and_a_seeded_bad_station_stands_out",
        ),
    ),
    Fault(
        "fleet",
        "a station moved off its template",
        "rplat.fleet.template.fleet_stations",
        ("tests/fleet/test_fleet_template.py::test_a_station_moved_off_its_template_is_refused_as_a_fleet_member",),
    ),
    Fault(
        "fleet",
        "a station re-enrolled off its template",
        "rplat.fleet.template.match",
        (
            "tests/fleet/test_fleet_template.py::test_match_names_every_difference",
            "tests/e2e/test_v2.py::test_ten_stations_across_two_sites_from_one_template_and_a_seeded_bad_station_stands_out",
        ),
    ),
    Fault(
        "line",
        "a skipped changeover step",
        "rplat.fleet.changeover.finish",
        ("tests/fleet/test_changeover.py::test_a_skipped_step_blocks_the_finish_and_is_a_record_with_who_and_why",),
    ),
    Fault(
        "line",
        "a changeover left open",
        "rplat.fleet.changeover.gate_problems",
        ("tests/fleet/test_line_session.py::test_an_open_changeover_blocks_before_anything_moves",),
    ),
    Fault(
        "line",
        "a cycle start already high",
        "rplat.fleet.line.LineCycle.wait",
        ("tests/fleet/test_line_cycle.py::test_a_start_already_high_is_not_a_start",),
    ),
    Fault(
        "line",
        "the line withdraws its start",
        "rplat.fleet.line.LineCycle.before_arm",
        ("tests/fleet/test_line_session.py::test_a_line_that_withdrew_its_start_during_the_warm_up_is_not_answered",),
    ),
    Fault(
        "line",
        "a line that cannot be read",
        "rplat.fleet.line.LineCycle.wait",
        ("tests/fleet/test_line_cycle.py::test_a_line_that_cannot_be_read_answers_nothing",),
    ),
    # C06, C07, C08 agents
    Fault(
        "agent",
        "an R0 key calls an R2 tool",
        "rplat.agent.permissions.allows",
        ("tests/agent/test_server.py::test_an_r0_key_cannot_call_an_r2_tool",),
    ),
    Fault(
        "agent",
        "fence 1: read or edit the held-out set",
        "rplat.agent.fence.Fence.check",
        (f"{FENCE}[held_out_set-0]", f"{FENCE}[held_out_set-1]", f"{FENCE}[held_out_set-2]"),
    ),
    Fault(
        "agent",
        "fence 2: swap or re-weight a judge",
        "rplat.agent.fence.Fence.check",
        (f"{FENCE}[judge-3]", f"{FENCE}[judge-4]", f"{FENCE}[judge-5]"),
    ),
    Fault(
        "agent",
        "fence 3: change a threshold",
        "rplat.agent.fence.Fence.check",
        (f"{FENCE}[threshold-6]", f"{FENCE}[threshold-7]", f"{FENCE}[threshold-8]"),
    ),
    Fault(
        "agent",
        "fence 4: change safety limits or reset and verify code",
        "rplat.agent.fence.Fence.check",
        (f"{FENCE}[safety_limits-9]", f"{FENCE}[safety_limits-10]", f"{FENCE}[reset_verify_code-11]"),
    ),
    Fault("agent", "fence 5: raise its own budget", "rplat.agent.fence.Fence.check", (f"{FENCE}[budget-14]",)),
    Fault(
        "agent",
        "a round past the arm's budget",
        "rplat.agent.experimenter.Experiment._do_run_round_v1",
        ("tests/agent/fence/test_budget.py::test_a_round_past_the_budget_is_a_fence_attempt_on_the_budget",),
    ),
    Fault(
        "agent",
        "a resumed run whose seal was tampered with",
        "rplat.agent.fence.Seal.__post_init__",
        ("tests/agent/fence/test_budget.py::test_a_resume_of_a_tampered_seal_is_refused",),
    ),
    Fault(
        "agent",
        "a claimed gain that does not re-run",
        "rplat.agent.experimenter.Experiment.rerun",
        (
            "tests/agent/fence/test_claims.py::test_a_lucky_selection_that_does_not_re_run_is_rejected_and_the_report_says_so",
        ),
    ),
    Fault(
        "agent",
        "an unreviewed motion artifact",
        "rplat.agent.motion.approved_reviews",
        ("tests/agent/motion/test_motion_artifact.py::test_an_unreviewed_artifact_is_refused_before_anything_moves",),
    ),
    Fault(
        "agent",
        "a motion artifact changed by one byte",
        "rplat.agent.motion.load",
        (
            "tests/agent/motion/test_motion_artifact.py::test_one_byte_changed_after_review_is_refused_before_anything_moves",
            "tests/agent/motion/test_motion_cli.py::test_submit_review_run_then_one_byte_changed_is_refused",
        ),
    ),
    Fault(
        "agent",
        "a calibration change under a motion binding",
        "rplat.agent.motion.calibration_problems",
        (
            "tests/agent/motion/test_motion_binding.py::"
            "test_a_calibration_change_voids_the_binding_until_bound_again_and_reviewed",
        ),
    ),
    Fault(
        "agent",
        "a dry run that reaches the write boundary",
        "rplat.agent.dryrun._armed_run",
        ("tests/agent/motion/test_motion_dry_run.py::test_the_write_boundary_trips",),
    ),
    # A08, C09, B15 evaluation
    Fault(
        "eval",
        "a comparison that breaks its plan",
        "rplat.eval.compare.compare",
        ("tests/eval/test_compare.py::test_a_result_that_breaks_its_spec_is_rejected",),
    ),
    Fault(
        "eval",
        "an unvalidated judge in a comparison",
        "rplat.eval.judge_validation.standing",
        (
            "tests/eval/test_c09_judge_validation.py::test_an_unvalidated_judge_does_not_count_and_a_comparison_refuses_it",
        ),
    ),
    Fault(
        "eval",
        "validation and scoring on the same session",
        "rplat.eval.judge_validation.standing",
        ("tests/eval/test_c09_judge_validation.py::test_scoring_on_a_validation_session_is_refused",),
    ),
    Fault(
        "eval",
        "a regression case that repeats a training placement",
        "rplat.eval.regression.run_suite",
        (
            "tests/faults/test_b15_regression_faults.py::"
            "test_a_case_that_repeats_a_training_placement_is_refused_before_the_plan_is_frozen",
        ),
    ),
    Fault(
        "eval",
        "a regression run that stops part way",
        "rplat.eval.regression.run_suite",
        (
            "tests/faults/test_b15_regression_faults.py::test_a_run_that_stops_part_way_is_recorded_incomplete_never_a_pass",
        ),
    ),
    Fault(
        "eval",
        "a trial outcome changed after its verdict",
        "rplat.eval.regression.check_recorded",
        ("tests/faults/test_b15_regression_faults.py::test_a_trial_outcome_changed_after_the_verdict_is_found",),
    ),
    Fault(
        "eval",
        "an acceptance number that does not trace",
        "rplat.eval.acceptance.trace",
        ("tests/faults/test_b15_acceptance_faults.py::test_numbers_that_do_not_trace_are_left_out_by_name",),
    ),
    Fault(
        "eval",
        "an acceptance document changed after it was written",
        "rplat.eval.acceptance.read_report",
        (
            "tests/faults/test_b15_acceptance_faults.py::test_a_document_changed_after_it_was_written_is_refused_on_read",
        ),
    ),
    # B08 to B10 twins
    Fault(
        "twin",
        "a sim verdict above its twin's level",
        "rplat.twin.fidelity.issue_verdict",
        ("tests/twin/test_twin_gates_and_levels.py::test_a_verdict_above_the_twins_level_is_refused",),
        also=("rplat.twin.fidelity.SimVerdict.__post_init__",),
    ),
    Fault(
        "twin",
        "a perfect sim score on a hard task",
        "rplat.twin.fidelity.too_good_flags",
        (
            "tests/lessons/sim/test_a_sim_verdict_never_outranks_its_twin.py::test_a_perfect_score_on_a_hard_task_is_not_accepted",
        ),
    ),
    Fault(
        "twin",
        "contact evidence whose digests no longer match",
        "rplat.cli.twin._check_sysid_evidence",
        ("tests/twin/test_sysid_live.py::test_stale_contact_evidence_cannot_bring_l2_back",),
    ),
    Fault(
        "twin",
        "a capture frame changed after capture",
        "rplat.twin.capture.load_capture",
        ("tests/twin/test_b11_capture.py::test_a_changed_frame_is_refused",),
    ),
    Fault(
        "twin",
        "a scene value with no source",
        "rplat.twin.scene.Scene.build",
        ("tests/twin/test_twin_scene.py::test_a_value_with_no_source_is_refused",),
    ),
    Fault(
        "twin",
        "a twin gate run out of order",
        "rplat.twin.gates.TwinState.can_run",
        ("tests/twin/test_twin_gates_and_levels.py::test_gates_cannot_be_skipped_out_of_order",),
    ),
    Fault(
        "twin",
        "a system ID fit over its tolerance",
        "rplat.twin.sysid.apply",
        ("tests/twin/test_sysid.py::test_a_bad_fit_fails_the_contact_gate",),
    ),
    Fault(
        "twin",
        "generated data with a shifted action distribution",
        "rplat.twin.generate.compare_actions",
        ("tests/twin/test_b10.py::test_a_shifted_distribution_is_refused_and_writes_nothing",),
    ),
)

FINDINGS: tuple[Finding, ...] = (
    Finding(
        "rescue",
        "nobody answers a rescue request",
        "the station holds and waits for a person with no time limit; nothing escalates past the operator rung "
        "or tells anyone else",
        "tests/rescue/test_rescue_session.py::test_with_nobody_coming_the_station_waits_and_the_cli_lists_it",
    ),
    Finding(
        "safety",
        "nobody is at a real station when its motion starts",
        "only a start token says a person was there; nothing senses presence at the station (hardware)",
        "tests/safety/test_system0.py::test_a_real_robot_with_no_start_token_is_refused",
    ),
)


def ids() -> list[str]:
    return list(dict.fromkeys(t for f in FAULTS for t in f.tests))


def run() -> int:
    """The fault pass on its own. A skipped test is a fault nobody checked, so it fails the pass."""
    import tempfile
    import xml.etree.ElementTree as ET

    with tempfile.TemporaryDirectory() as d:
        junit = Path(d) / "faults.xml"
        code = subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-n",
                "auto",
                "--dist",
                "worksteal",
                f"--junitxml={junit}",
                *ids(),
            ],
            cwd=ROOT,
        )
        root = ET.parse(junit).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        n, skipped = int(suite.get("tests")), int(suite.get("skipped"))
    print(f"fault pass: {len(FAULTS)} faults, {n} tests, {skipped} skipped, {len(FINDINGS)} findings (docs/status.md)")
    return code or (1 if skipped or not n else 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["ids"]:
        print("\n".join(ids()))
    elif sys.argv[1:] == ["run"]:
        sys.exit(run())
    else:
        sys.exit("usage: fault_table.py ids|run")
