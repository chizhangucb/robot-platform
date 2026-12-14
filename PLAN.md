# rplat build plan

Internal robot deployment platform. Source proposal: "Robot deployment platform proposal" (Claude Doc, private). This file is the build plan and the brief every builder reads first.

## Ground rules

- **From scratch.** No code copied from Aftershock or arms-lab. Their lessons are requirements (listed below), reimplemented and tested here. Mature open source (MuJoCo, LeRobot formats, MCAP, Parquet, FastAPI, SQLAlchemy) is used as libraries.
- **Agnostic at every slot.** Each module is an interface in `rplat.slots` with a registry, a conformance test, and at least one working adapter. Nothing outside an adapter imports a vendor SDK.
- **Local-first, offline-first.** Default stack runs on one machine with no network: SQLite, local blob dir, local training. Postgres/Supabase, S3/R2/B2, cloud GPUs, ClickHouse are adapters selected by config.
- **System 0 is platform code.** Safety limits, step limit, watchdog and e-stop never live in a model or adapter. Every action passes through `rplat.safety` before a robot adapter sees it.
- **Every number has lineage.** Results trace to station snapshot, dataset revision, checkpoint and trial plan.
- **Agents act through the same API as people.** They cannot change eval sets, judges, thresholds or safety limits (the fence), enforced in code.
- No China stack (out of scope for now).

## Layout

```
src/rplat/
  schema/      pydantic records: station, session, episode, frame tags, dataset revision,
               checkpoint, trial plan, comparison, promotion, labels, sites, templates, rollouts
  store/       metadata store (SQLAlchemy: sqlite default, postgres adapter) + blob store
               (local dir, S3-compatible) + lineage queries
  data/        MCAP raw logging, Parquet episode index, LeRobot-format export, open-format exports
  safety/      System 0: limits, step limit, watchdog, e-stop, safety envelope
  slots/       interfaces + registry: robot, policy, planner, simulator, trainer, blob, store,
               metrics, renderer, line_io
  adapters/    robot: sim (mujoco), replay, so101 (lerobot-compatible serial, lazy import)
               policy: scripted, bc_mlp (numpy), lerobot (lazy), openpi_ws, gr00t_zmq, http
               trainer: local, skypilot (task yaml + launch), hf_jobs; cost estimator
               planner: none, rule, local_vlm (openai-compatible http), frontier (anthropic)
               metrics: sqlite, clickhouse
               line_io: fake, modbus_tcp, opcua (lazy)
               renderer: mujoco, splat (interface + stub)
  station/     station agent: discovery by serial, snapshots, health checks, integrity gate,
               upload/sync queue (offline buffer), heartbeat, run loop at control rate
  rescue/      takeover state machine with leader auto-sync and blend, per-frame source tags,
               monitors (stuck, drift, anomaly), failure judge, rescue queue across robots
  eval/        trial planner (paired, interleaved, fixed initial conditions), stats (Wilson,
               two-proportion, SPRT, rule of three), regression suite, acceptance report
  improve/     recipes (fine-tune, DAgger rounds, RECAP-lite, sim co-training, small-head RL),
               dataset mixing, stage advisor (continue / climb / stop), value-model trial gate
  twin/        scene.yaml (value, uncertainty, source per parameter), fidelity L1-L3, system ID
               calibration, domain randomization, failure reproduction, sim co-training generator
  agent/       experiment agent with fence and budget, planner tiers (System 2 seat),
               MCP tool server over the platform API
  fleet/       sites, multi-site templates, cross-site comparison, staged rollouts (canary,
               rollback), on-prem packaging, line integration kit
  api/         FastAPI app: REST for everything + web UI (Jinja + HTMX)
  cli.py       `rplat` command
tests/         unit + conformance + end-to-end sim loop
```

## Lessons carried over as requirements (from arms-lab and Aftershock audits)

1. Cameras and arms are bound by serial/unique id, never OS index; live view checked against a reference image.
2. Calibration is versioned in the station snapshot; any change is detected and blocks comparison.
3. Takeover: follower holds, leader driven to follower pose, "matched" cue, leader released after 1 s, follower blends into leader over 0.5 s. A flag disables leader drive.
4. Per-frame source tag: auto, pause, human, corrector; plus the standard intervention flag. Pause and blend frames never train.
5. Episodes can be marked invalid or test-only; the dataset split refuses them; ambiguous ones go to review.
6. Comparisons are paired: same initial conditions for both checkpoints, alternating order.
7. Safety watchdog and step limit are mandatory (Aftershock v1 removed them).
8. Everything is multi-station from day one (Aftershock v1 was keyed to one station).

## Milestones (all built now; v2 included)

- **M1 core:** schema, store (sqlite + postgres), blob (local + s3), data formats, safety, slot registry, CLI skeleton.
- **M2 slots:** all adapters above with conformance tests; sim robot on a from-scratch MJCF SO-101-like arm.
- **M3 loop:** station agent, integrity gate, sync queue, trials and stats, rescue, monitors, stage advisor, recipes, training backends, promotion.
- **M4 intelligence:** twins (L1-L3, system ID, randomization, reproduction), experiment agent with fence, planner tiers, MCP server.
- **M5 fleet:** sites, templates, cross-site comparison, staged rollouts, metrics adapters, line I/O, on-prem packaging (docker compose).
- **M6 app:** web UI (connect, define, collect coverage map, rounds, rescue console, failures, A/B, experiments, acceptance report, fleet).
- **M7 end-to-end:** a scripted sim deployment runs the whole loop with no network: connect, baseline, collect, gate, train, A/B, decide, promote, operate, rescue, retrain, rollout to a second sim station.

## Done means

- `uv run pytest` green, including conformance tests for every slot and the end-to-end sim loop.
- `rplat demo` runs the end-to-end loop and opens the web app with the results.
- What needs real hardware, credentials or money is listed in `docs/NEEDS.md`, with exactly how to switch it on.
