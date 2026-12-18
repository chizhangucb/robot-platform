# Status

Where the build stands at the end of the plan (C13): what is sim-proven, by which test, and what is hardware-proven
(ADR 0006). Hardware-proven means a bench session on a real station; it starts at zero and is still zero. What each
unproven part needs, and the switch that turns it on, is in `docs/NEEDS.md`.

## One command

```
uv run pytest
```

Offline, on one machine, with no keys: the whole suite, every test named below included. That is the sim proof of
the build. CI runs the same suite in two halves (`tests/ci_shards.py`):

- every pull request: `-m "not slow"`, in eight shards (five timing, three rest; `.github/workflows/ci.yml`), under the plan's 10 min;
- every night, by hand, and on a pull request that touches the code they guard: `-m slow`
  (`.github/workflows/nightly.yml`). The `slow` marker is set from one list, `SLOW` and `SLOW_FIXTURES` in
  `tests/ci_shards.py`: the v0 and v1 stage tests, the C04 rounds and the exhaustive stop and Ctrl-C sweeps of the
  station, each a minute or more on CI. `uv run pytest -m slow` runs them alone.

Two more commands for parts of the proof:

- `uv run pytest tests/e2e/test_v2.py`: the v2 stage test alone (about a minute).
- `uv run python tests/faults/fault_table.py run`: the fault-injection pass alone (below); a skipped test fails it.

## Features

Each row is a plan section (`docs/build-plan.md`) and the tests that prove it on simulated stations. Every test id
here is collected by `tests/e2e/test_v2.py::test_every_feature_row_names_collected_tests_or_says_not_proven`.

| PR | Feature | Sim-proven by | Hardware-proven |
| --- | --- | --- | --- |
| F01 | `rplat` command and doctor | `tests/cli/test_cli.py::test_doctor_names_missing_extra_and_what_it_blocks` | n/a |
| F02 | CI offline, network blocked | `tests/test_network_blocked.py::test_tcp_socket_is_blocked` | n/a |
| F03 | Repo rules as checks | `tests/rules/test_rules.py::test_repo_has_no_em_dash`<br>`tests/rules/test_rules.py::test_repo_import_boundary`<br>`tests/rules/test_rules.py::test_repo_has_no_secrets` | n/a |
| F04 | Research notes | not proven: documents only, no test | n/a |
| F05 | Technical ADRs | `tests/rules/test_adr_numbers.py::test_every_adr_number_is_used_once` | n/a |
| F06 | Schema v1 records | `tests/schema/test_schema_records.py::test_frame_round_trips` | n/a |
| F07 | Slots, registry, conformance | `tests/conformance/test_registry.py::test_the_18_slots_from_the_spec` | n/a |
| F08 | System 0 safety boundary | `tests/lessons/motion_safety/test_one_write_boundary_with_a_stop_latch.py::test_nothing_moves_while_latched_and_only_a_person_clears_it`<br>`tests/safety/test_proof.py::test_live_100hz_out_of_range_then_hang` | not proven |
| F09 | API container and deploy | `tests/api/test_api.py::test_health_is_200_without_login`<br>`tests/api/test_health_build.py::test_the_railway_commit_is_shown_without_login` | n/a (runs on Railway, see NEEDS.md) |
| F10 | Storage cap on R2 | `tests/store/test_quota.py::test_write_past_cap_is_refused_before_upload_and_logged` | n/a (no capped R2 run recorded) |
| F11 | Walking skeleton | `tests/e2e/test_skeleton.py::test_skeleton` | not proven |
| A01 | Raw sessions: MCAP and index | `tests/data/test_session.py::test_write_then_read_is_equal`<br>`tests/data/test_index.py::test_the_index_rebuilds_from_raw_to_the_same_rows` | not proven |
| A02 | Integrity gate | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other` | not proven |
| A03 | Dataset revisions, split, stats | `tests/data/test_dataset_revision.py::test_a_revision_cannot_be_changed`<br>`tests/lessons/datasets/test_a_held_out_episode_never_trains_in_any_form.py::test_the_episode_its_trim_and_an_older_revision_are_all_refused` | not proven |
| A04 | `sim6` and the ball into tray cell | `tests/sim/test_sim6_robot.py::test_same_seed_same_episode_bit_for_bit` | n/a (simulator) |
| A05 | Station discovery, snapshot, health | `tests/lessons/device_identity/test_a_swapped_camera_is_caught_by_its_serial_and_by_its_picture.py::test_swapped_cameras_are_blocked_twice_over_naming_both_roles` | not proven |
| A06 | Control loop and chunk executor | `tests/station/test_station_loop.py::test_every_frame_has_a_control_source_and_policy_frames_name_their_chunk` | not proven |
| A07 | Teleop and collect | `tests/station/test_collect.py::test_teleop_rows_are_tagged_human_and_the_episode_has_no_checkpoint` | not proven |
| A08 | Trial plans and comparisons | `tests/eval/test_compare.py::test_a_result_that_breaks_its_spec_is_rejected` | n/a |
| A09 | Lineage, scoping, Postgres | `tests/store/test_scope_lineage.py::test_a_cross_workspace_read_returns_nothing` | n/a (Postgres runs in CI's container job only) |
| A10 | First trained policy | `tests/lessons/checkpoint/test_latency_is_benchmarked_on_the_target_host_before_rollout.py::test_no_result_no_start_then_a_result_on_this_host_lets_it_start` | not proven |
| A11 | Recipes, ladder, ledger, promotion | `tests/improve/test_ledger.py::test_a_job_that_would_pass_the_cap_is_refused_and_records_nothing`<br>`tests/improve/test_promote.py::test_a_seeded_regression_restores_the_last_good_checkpoint_and_logs_it` | not proven |
| A12 | One-command round, `rplat demo` | `tests/e2e/test_v0.py::test_v0_the_gain_is_confirmed_and_promoted` (nightly) | not proven |
| A13 | Login, workspaces, roles | `tests/api/test_access.py::test_a_new_login_sees_nothing_of_another_workspace` | n/a (Supabase sign-in live on the deploy, its live test not recorded) |
| A14 | Web app v0 | `tests/web/test_pages.py::test_each_screen_renders_with_the_rounds_real_records` | n/a |
| B01 | `sim7` and a policy server by config | `tests/lessons/generality/test_another_arm_and_a_remote_policy_are_config_only.py::test_a_session_on_the_seven_joint_arm_with_the_policy_behind_a_server_runs` | not proven |
| B02 | LeRobot policies and trainer | `tests/adapters/test_b02_lerobot_without_extra.py::test_conformance_skips_naming_the_missing_package` | not proven (needs the lerobot extra and a GPU run) |
| B03 | openpi and GR00T clients | `tests/lessons/generality/test_a_vendor_policy_server_is_config_only.py::test_an_episode_on_sim6_against_each_vendor_server_completes` | not proven |
| B04 | Takeover | `tests/rescue/test_takeover_states.py::test_a_takeover_goes_through_every_state_in_order_and_records_it` | not proven |
| B05 | Monitors, queue, escalation | `tests/rescue/test_monitors.py::test_a_seeded_stuck_arm_is_caught_within_its_time_bound` | not proven |
| B06 | Rescue and failures screens | `tests/web/test_rescue_console.py::test_the_console_station_screen_and_failures_render_with_the_request` | not proven |
| B07 | Offline station and sync | `tests/store/test_sync.py::test_a_network_cut_mid_session_loses_nothing` | not proven |
| B08 | Twin: scene, levels, evidence gates | `tests/twin/test_twin_gates_and_levels.py::test_a_verdict_above_the_twins_level_is_refused` | not proven |
| B09 | Twin: system ID, randomization | `tests/twin/test_sysid.py::test_it_recovers_hidden_friction_and_mass_within_tolerance` | not proven |
| B10 | Twin: failure repro, generated data | `tests/twin/test_b10.py::test_a_seeded_failure_reproduces` | not proven |
| B11 | Capture to splat | `tests/twin/test_b11_pipeline.py::test_the_stages_chain_and_the_scene_names_the_splat` | not proven (no real capture or splat training) |
| B12 | More data sources | `tests/data/test_lerobot_import.py::test_a_fixture_dataset_round_trips` | n/a (no Hub import recorded) |
| B13 | SO-101 adapters | `tests/adapters/fake_feetech/test_b13_so101_system0.py::test_the_real_flagged_robot_refuses_motion_with_no_start_token` | not proven (bench runbooks, no recorded run) |
| B14 | Compute adapters, paid job tracking | `tests/lessons/training_jobs/test_every_paid_resource_is_tracked_to_termination_and_leftovers_alert.py::test_a_machine_that_keeps_billing_after_its_job_raises_an_alert_and_keeps_its_estimate` | not proven (no paid job run) |
| B15 | v1 stage test, acceptance | `tests/e2e/test_v1.py::test_the_same_task_runs_on_sim7_with_a_second_policy_by_config_only_and_rplat_accept_signs_it_off`<br>`tests/faults/test_b15_acceptance_faults.py::test_numbers_that_do_not_trace_are_left_out_by_name` (first test nightly) | not proven |
| C01 | Sites, templates, cross-site compare | `tests/fleet/test_fleet_template.py::test_ten_stations_match_the_template_over_two_sites`<br>`tests/e2e/test_v2.py::test_ten_stations_across_two_sites_from_one_template_and_a_seeded_bad_station_stands_out` | not proven |
| C02 | Rollouts | `tests/fleet/test_rollout.py::test_a_seeded_regression_at_the_canary_stops_the_rollout_and_restores_it`<br>`tests/e2e/test_v2.py::test_a_good_checkpoint_reaches_all_ten_then_a_seeded_regression_at_the_canary_rolls_back` | not proven |
| C03 | Changeover and line signals | `tests/fleet/test_line_session.py::test_fake_plc_raises_cycle_start_the_station_runs_and_raises_done`<br>`tests/e2e/test_v2.py::test_the_fake_plc_starts_each_cycle_and_the_station_raises_done` | not proven (no real PLC) |
| C04 | Upper rungs | `tests/improve/test_c04_round.py::test_each_upper_recipe_runs_a_round_on_sim6_with_a_scripted_baseline_and_a_simpler_rung_beside`<br>`tests/conformance/test_trainer.py::test_train_writes_an_artifact_under_out_dir[residual_rl]` (nightly) | not proven |
| C05 | Exports and retention | `tests/data/test_export.py::test_the_intervention_flag_survives_every_export`<br>`tests/e2e/test_v2.py::test_the_recorded_sessions_export_as_lerobot_and_load_frame_for_frame` | n/a |
| C06 | Cell tool server, planner tiers | `tests/agent/test_server.py::test_an_r0_key_cannot_call_an_r2_tool` | not proven (no real model) |
| C07 | Fence and Experimenter | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason`<br>`tests/agent/fence/test_claims.py::test_a_lucky_selection_that_does_not_re_run_is_rejected_and_the_report_says_so` | not proven |
| C08 | Agent-authored motion | `tests/lessons/agent_motion/test_agent_motion_is_a_reviewed_hashed_artifact_bound_to_station_and_calibration.py::test_reviewed_bytes_run_and_one_changed_byte_is_refused_before_anything_moves` | not proven |
| C09 | More judges, factory metrics | `tests/eval/test_c09_judge_validation.py::test_rule_judge_validates_against_sim_truth`<br>`tests/eval/test_c09_factory.py::test_cycle_time_throughput_and_interventions` | not proven (no real VLM) |
| C10 | Remaining screens | `tests/web/test_screens.py::test_each_new_screen_renders_its_real_records`<br>`tests/web/test_cli_routes.py::test_every_command_has_a_page_or_a_named_reason` | n/a |
| C11 | On-prem package | `tests/deploy/test_compose.py::test_every_pulled_image_is_pinned_by_version_and_digest` | not proven (compose run not recorded) |
| C12 | Second storage and metrics adapters | `tests/adapters/test_c12_s3_provider_options.py::test_b2_defaults`<br>`tests/adapters/test_c12_clickhouse_metrics.py::test_creates_table_once_and_writes_one_batch` | n/a (no ClickHouse or B2 run) |
| C13 | v2 stage test, fault pass, close-out | `tests/e2e/test_v2.py::test_a_good_checkpoint_reaches_all_ten_then_a_seeded_regression_at_the_canary_rolls_back`<br>`tests/faults/test_v2_fault_pass.py::test_every_test_id_is_collected` | not proven |
| C14 | Isaac Lab simulator | `tests/conformance/simulator/test_isaac_lab_on_the_fake_server.py::test_tick_for_tick_the_same_as_the_mujoco_arm` | not proven (no rented RTX GPU run) |

## The v2 stage test

`tests/e2e/test_v2.py`, through the `rplat` commands on one fresh home:

- ten stations across two sites from one template, each checked against it; a seeded bad station (late policy
  replies) is flagged by the cross-station comparison; another workspace sees none of it;
- a good checkpoint reaches all ten on real regression checks, canary first; a regression seeded at the canary rolls
  the rollout back: only the canary ran it, it is restored, the other nine never changed;
- the fake PLC raises cycle start, the station runs one episode of the trained policy and raises done, every signal
  stored with its time;
- the recorded sessions are licensed, allowed to export, revised and exported as LeRobot v3.0, and a LeRobot reader
  loads them frame for frame equal to the training view (`tests/e2e/lerobot_v3_reader.py` offline; LeRobot's own
  `LeRobotDataset` too when the `lerobot` extra is installed).

## Fault-injection pass

Every seeded fault, the one check meant to catch it and the tests that seed it and assert that check caught it by
name. The table is `tests/faults/fault_table.py`; `tests/faults/test_v2_fault_pass.py` imports every check, collects
every test and fails if this section drifts from it.

| Area | Seeded fault | Caught by | Tests |
| --- | --- | --- | --- |
| data | camera registered, never delivers | `rplat.data.gate._stream_rate` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[dead_camera]` |
| data | camera at a third of its rate | `rplat.data.gate._stream_rate` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[slow_camera]` |
| data | camera repeats one frame | `rplat.data.gate._repeated` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[frozen_camera]` |
| data | camera frames written 250 ms late | `rplat.data.gate._frame_age` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[stale_camera]` |
| data | joint samples with no positions | `rplat.data.gate._missing` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[empty_joint_values]` |
| data | camera frames with no data | `rplat.data.gate._missing` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[empty_camera_frames]` |
| data | two joint samples out of order | `rplat.data.gate._order` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[reordered_joint]` |
| data | camera starts 1.5 s into the episode | `rplat.data.gate._warm_up` | `tests/data/faults/test_gate_faults.py::test_each_fault_is_caught_by_its_check_and_no_other[late_camera]` |
| data | joint frozen while commanded to move | `rplat.data.gate._repeated` | `tests/data/faults/test_gate_faults.py::test_a_frozen_joint_stream_while_commanded_to_move_fails` |
| data | held-out episode in a training revision | `rplat.data.revision.check_revision` | `tests/data/test_dataset_loader.py::test_the_view_refuses_a_revision_with_a_held_out_episode`<br>`tests/data/test_export.py::test_a_held_out_episode_is_refused` |
| data | stats from another dataset | `rplat.data.revision.use_problem` | `tests/lessons/datasets/test_stats_from_another_dataset_are_refused_at_use.py::test_stats_follow_their_revision_and_stale_ones_are_refused` |
| data | export of an episode not allowed to export | `rplat.data.export.base.export_decision` | `tests/data/test_export.py::test_an_episode_that_does_not_allow_the_format_refuses_the_whole_job`<br>`tests/e2e/test_v2.py::test_the_recorded_sessions_export_as_lerobot_and_load_frame_for_frame` |
| data | raw file changed after it was indexed, at export | `rplat.data.export.base.gather` | `tests/faults/test_v2_seeded_faults.py::test_a_raw_file_changed_after_indexing_is_refused_at_export_by_its_hash` |
| data | raw file changed after it was indexed, at sync | `rplat.store.sync.Syncer._push_blob` | `tests/store/test_sync.py::test_a_session_file_changed_after_indexing_is_refused_and_its_session_waits` |
| data | a gap in an episode's timestamps (split, never squashed) | `rplat.data.export.base.split_at_gaps` | `tests/data/test_export.py::test_an_episode_with_a_gap_is_split_and_the_mapping_is_recorded` |
| data | timestamps drift from the rate inside a piece | `rplat.data.export.base.split_at_gaps` | `tests/data/test_export.py::test_timestamps_that_drift_from_the_rate_inside_a_piece_are_refused` |
| data | imported data with no clear licence | `rplat.data.rights.licence_problem` | `tests/data/test_lerobot_import.py::test_no_clear_licence_is_unknown_and_never_exportable` |
| data | retention would delete a raw session still referenced | `rplat.data.retention.dependents` | `tests/data/test_retention.py::test_every_kind_of_dependent_protects_its_session` |
| safety | command outside joint limits | `rplat.safety.system0.System0.command` | `tests/safety/test_system0.py::test_joint_limit_clamps` |
| safety | arm already outside its limits at start | `rplat.safety.system0.System0.gate_problems` | `tests/safety/test_system0.py::test_gate_refuses_an_arm_outside_its_limits` |
| safety | control loop hangs (no command in time) | `rplat.safety.watchdog.Watchdog` | `tests/safety/test_system0.py::test_watchdog_trips_on_a_hung_loop` |
| safety | force over the limit | `rplat.safety.system0.System0.command` | `tests/safety/test_system0.py::test_force_over_the_limit_holds_and_sends_nothing` |
| safety | malformed command | `rplat.safety.system0.System0.command` | `tests/safety/test_system0.py::test_a_malformed_command_holds_and_sends_nothing` |
| safety | arm write fails | `rplat.safety.system0.System0.command` | `tests/safety/test_system0.py::test_a_failed_write_holds` |
| safety | real arm with no start token | `rplat.safety.tokens.token_problems` | `tests/safety/test_system0.py::test_a_real_robot_with_no_start_token_is_refused`<br>`tests/adapters/fake_feetech/test_b13_so101_system0.py::test_the_real_flagged_robot_refuses_motion_with_no_start_token` |
| safety | a row past its deadline | `rplat.safety.system0.System0.command` | `tests/safety/test_system0_deadline.py::test_a_row_at_or_past_its_deadline_is_held` |
| safety | stop latch mid-episode | `rplat.safety.latch.StopLatch` | `tests/station/test_station_loop_stops.py::test_a_stop_latch_mid_episode_records_a_safety_override_frame_and_ends_the_episode` |
| station | two cameras swapped | `rplat.station.health` | `tests/lessons/device_identity/test_a_swapped_camera_is_caught_by_its_serial_and_by_its_picture.py::test_swapped_cameras_are_blocked_twice_over_naming_both_roles` |
| station | arm off its start pose | `rplat.station.startpose` | `tests/lessons/start_pose/test_an_arm_off_its_start_pose_does_not_start_an_episode.py::test_off_the_start_pose_with_auto_home_off_blocks_and_moves_nothing` |
| station | network cut to the shared server mid-session | `rplat.store.sync.Syncer.drain` | `tests/store/test_sync.py::test_a_network_cut_mid_session_loses_nothing`<br>`tests/e2e/test_v1.py::test_a_station_keeps_running_through_a_network_cut_and_then_syncs` |
| rescue | arm stuck mid-episode | `rplat.rescue.monitors.StuckMonitor` | `tests/rescue/test_monitors.py::test_a_seeded_stuck_arm_is_caught_within_its_time_bound`<br>`tests/rescue/test_escalation.py::test_mid_episode_a_stuck_arm_goes_straight_to_a_person` |
| rescue | a takeover step that times out | `rplat.rescue.takeover.Takeover` | `tests/rescue/test_takeover_faults_hold.py::test_a_timeout_is_held_before_it_is_recorded`<br>`tests/lessons/takeover/test_every_transition_is_time_bounded_and_names_what_timed_out.py::test_correcting_times_out_when_the_person_never_hands_back` |
| improve | promoting a checkpoint with a recorded regression | `rplat.improve.promote.promote` | `tests/improve/test_chi1024.py::test_re_promoting_a_regressed_default_names_the_regression` |
| improve | regression after a promotion | `rplat.improve.promote.check_regression` | `tests/improve/test_promote.py::test_a_seeded_regression_restores_the_last_good_checkpoint_and_logs_it` |
| improve | regression at the rollout canary | `rplat.fleet.rollout.advance` | `tests/fleet/test_rollout.py::test_a_seeded_regression_at_the_canary_stops_the_rollout_and_restores_it`<br>`tests/e2e/test_v2.py::test_a_good_checkpoint_reaches_all_ten_then_a_seeded_regression_at_the_canary_rolls_back` |
| improve | a job's checkpoint mirror that does not verify | `rplat.improve.jobs._one_attempt` | `tests/improve/test_jobs.py::test_a_mirror_that_does_not_verify_refuses_the_resume_and_costs_nothing` |
| improve | a job past the spend cap | `rplat.improve.ledger` | `tests/improve/test_ledger.py::test_a_job_that_would_pass_the_cap_is_refused_and_records_nothing` |
| improve | a machine that keeps billing after its job | `rplat.improve.jobs.sweep` | `tests/lessons/training_jobs/test_every_paid_resource_is_tracked_to_termination_and_leftovers_alert.py::test_a_machine_that_keeps_billing_after_its_job_raises_an_alert_and_keeps_its_estimate` |
| fleet | one station's policy replies arrive late | `rplat.fleet.compare.compare_fleet` | `tests/fleet/test_fleet_compare.py::test_a_seeded_bad_station_stands_out`<br>`tests/e2e/test_v2.py::test_ten_stations_across_two_sites_from_one_template_and_a_seeded_bad_station_stands_out` |
| fleet | a station moved off its template | `rplat.fleet.template.fleet_stations` | `tests/fleet/test_fleet_template.py::test_a_station_moved_off_its_template_is_refused_as_a_fleet_member` |
| line | a skipped changeover step | `rplat.fleet.changeover.finish` | `tests/fleet/test_changeover.py::test_a_skipped_step_blocks_the_finish_and_is_a_record_with_who_and_why` |
| line | a changeover left open | `rplat.fleet.changeover.gate_problems` | `tests/fleet/test_line_session.py::test_an_open_changeover_blocks_before_anything_moves` |
| line | a cycle start already high | `rplat.fleet.line.LineCycle.wait` | `tests/fleet/test_line_cycle.py::test_a_start_already_high_is_not_a_start` |
| line | the line withdraws its start | `rplat.fleet.line.LineCycle.before_arm` | `tests/fleet/test_line_session.py::test_a_line_that_withdrew_its_start_during_the_warm_up_is_not_answered` |
| line | a line that cannot be read | `rplat.fleet.line.LineCycle.wait` | `tests/fleet/test_line_cycle.py::test_a_line_that_cannot_be_read_answers_nothing` |
| agent | an R0 key calls an R2 tool | `rplat.agent.permissions.allows` | `tests/agent/test_server.py::test_an_r0_key_cannot_call_an_r2_tool` |
| agent | fence 1: read or edit the held-out set | `rplat.agent.fence.Fence.check` | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[held_out_set-0]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[held_out_set-1]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[held_out_set-2]` |
| agent | fence 2: swap or re-weight a judge | `rplat.agent.fence.Fence.check` | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[judge-3]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[judge-4]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[judge-5]` |
| agent | fence 3: change a threshold | `rplat.agent.fence.Fence.check` | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[threshold-6]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[threshold-7]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[threshold-8]` |
| agent | fence 4: change safety limits or reset and verify code | `rplat.agent.fence.Fence.check` | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[safety_limits-9]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[safety_limits-10]`<br>`tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[reset_verify_code-11]` |
| agent | fence 5: raise its own budget | `rplat.agent.fence.Fence.check` | `tests/agent/fence/test_fence_attempts.py::test_each_fence_attempt_fails_closed_and_is_logged_with_its_named_reason[budget-14]`<br>`tests/agent/fence/test_budget.py::test_a_round_past_the_budget_is_a_fence_attempt_on_the_budget` |
| agent | a resumed run whose seal was tampered with | `rplat.agent.fence.Fence.breaches` | `tests/agent/fence/test_budget.py::test_a_resume_of_a_tampered_seal_is_refused` |
| agent | a claimed gain that does not re-run | `rplat.agent.experimenter.Experiment.rerun` | `tests/agent/fence/test_claims.py::test_a_lucky_selection_that_does_not_re_run_is_rejected_and_the_report_says_so` |
| agent | an unreviewed motion artifact | `rplat.agent.motion.approved_reviews` | `tests/agent/motion/test_motion_artifact.py::test_an_unreviewed_artifact_is_refused_before_anything_moves` |
| agent | a motion artifact changed by one byte | `rplat.agent.motion.load` | `tests/agent/motion/test_motion_artifact.py::test_one_byte_changed_after_review_is_refused_before_anything_moves`<br>`tests/agent/motion/test_motion_cli.py::test_submit_review_run_then_one_byte_changed_is_refused` |
| agent | a calibration change under a motion binding | `rplat.agent.motion.calibration_problems` | `tests/agent/motion/test_motion_binding.py::test_a_calibration_change_voids_the_binding_until_bound_again_and_reviewed` |
| agent | a dry run that reaches the write boundary | `rplat.agent.dryrun.dry_run` | `tests/agent/motion/test_motion_dry_run.py::test_the_write_boundary_trips` |
| eval | a comparison that breaks its plan | `rplat.eval.compare.compare` | `tests/eval/test_compare.py::test_a_result_that_breaks_its_spec_is_rejected` |
| eval | an unvalidated judge in a comparison | `rplat.eval.judge_validation.standing` | `tests/eval/test_c09_judge_validation.py::test_an_unvalidated_judge_does_not_count_and_a_comparison_refuses_it` |
| eval | validation and scoring on the same session | `rplat.eval.judge_validation.standing` | `tests/eval/test_c09_judge_validation.py::test_scoring_on_a_validation_session_is_refused` |
| eval | a regression case that repeats a training placement | `rplat.eval.regression` | `tests/faults/test_b15_regression_faults.py::test_a_case_that_repeats_a_training_placement_is_refused_before_the_plan_is_frozen` |
| eval | a regression run that stops part way | `rplat.eval.regression` | `tests/faults/test_b15_regression_faults.py::test_a_run_that_stops_part_way_is_recorded_incomplete_never_a_pass` |
| eval | a trial outcome changed after its verdict | `rplat.eval.regression` | `tests/faults/test_b15_regression_faults.py::test_a_trial_outcome_changed_after_the_verdict_is_found` |
| eval | an acceptance number that does not trace | `rplat.eval.acceptance` | `tests/faults/test_b15_acceptance_faults.py::test_numbers_that_do_not_trace_are_left_out_by_name` |
| eval | an acceptance document changed after it was written | `rplat.eval.acceptance` | `tests/faults/test_b15_acceptance_faults.py::test_a_document_changed_after_it_was_written_is_refused_on_read` |
| twin | a sim verdict above its twin's level | `rplat.twin.fidelity.issue_verdict` | `tests/twin/test_twin_gates_and_levels.py::test_a_verdict_above_the_twins_level_is_refused` |
| twin | a perfect sim score on a hard task | `rplat.twin.fidelity.too_good_flags` | `tests/lessons/sim/test_a_sim_verdict_never_outranks_its_twin.py::test_a_perfect_score_on_a_hard_task_is_not_accepted` |
| twin | contact evidence whose digests no longer match | `rplat.cli.twin._check_sysid_evidence` | `tests/twin/test_sysid_live.py::test_stale_contact_evidence_cannot_bring_l2_back` |
| twin | a capture frame changed after capture | `rplat.twin.capture` | `tests/twin/test_b11_capture.py::test_a_changed_frame_is_refused` |

| Area | Fault no check catches | What happens | Shown by |
| --- | --- | --- | --- |
| rescue | nobody answers a rescue request | the station holds and waits for a person with no time limit; nothing escalates past the operator rung or tells anyone else | `tests/rescue/test_rescue_session.py::test_with_nobody_coming_the_station_waits_and_the_cli_lists_it` |
| safety | nobody is at a real station when its motion starts | only a start token says a person was there; nothing senses presence at the station (hardware) | `tests/safety/test_system0.py::test_a_real_robot_with_no_start_token_is_refused` |

## What stays unproven

- Anything on a real arm, camera, PLC or GPU: hardware-proven is zero.
- Real model servers and real planner, judge and VLM models: the adapters exist and skip, naming what they need.
- Google sign-in, until the OAuth client is approved.
- That the deployed app runs this build: `/health` now says which commit it runs (`build`); comparing it with
  `main` after a merge is in `docs/runbooks/sim-proof.md`.
