# rplat build plan

Internal robot deployment platform. Spec: [Robot deployment platform proposal](https://claude.ai/artifact/GUzKydgotc1pktbw6iEsRQ) (private Claude Doc). This file is the build plan and the brief every builder reads first.

Status: **plan only, nothing past commit `528c7c5` is built.** Execution starts when Chi says go.

## 1. Decisions this plan is built on

Latest wins. Where the proposal doc disagrees, this list wins and the doc is stale.

- **Internal tool first.** Outside users later, on a concrete need. Scoped records keep that a feature.
- **From scratch.** No code lifted from Aftershock, arms-lab or the old replica (the proposal's "Build versus reuse" section says lift; that is superseded). Their lessons come over as requirements and tests (section 6). Mature open source and managed services are fine as libraries and adapters.
- **Agnostic at every slot**: model, hardware, sensors, teleop device, simulator, data source, pipeline step, post-training method, compute, storage.
- **Scope: v0 + v1 + v2 together.** China stack out.
- **Days, not months.**
- **Plan first, then run to completion** with no day-by-day check-ins.

## 2. What "days" can and cannot buy

Straight talk before the plan, so "done" means the same thing to both of us.

- **Buildable in days (my estimate: 6 build days with parallel agents):** all the software for v0 to v2, proven end to end against simulated stations on this Mac with no network, no accounts and no spend.
- **Not compressible by more agents:**
  - Real-arm proof. No robot is attached to this Mac, but the SO-101 bench at Yusuke's place is reachable through the agents in the Huddo Arm Lab room. Main contact is Chi's leader (robotics), Chi's Hermes agent; Office Mac agent and Simulator worker are also there. So hardware proof runs inside the build, from Wave 1 on, not after it. Limits: bench time is shared, and every motion still needs a person at the arm giving the start.
  - Real trial counts. Telling 80% from 90% takes about 200 trials per arm (proposal, "What the research says", item 5). That is robot hours, not code.
  - The proposal's v1 and v2 exit tests (a customer station passing acceptance; ten stations across two sites). Those need sites. In this build they are replaced by sim equivalents (section 9).
  - Accounts are set up before the build starts (Chi, 2026-12-13): Supabase, Cloudflare R2, one GPU cloud, a Hugging Face token, an Anthropic API key. Real adapters run their conformance tests against the real service from day one. Local fakes stay for offline CI.
- So every feature has two labels in the tracker: **sim-proven** (this build) and **hardware-proven** (bench sessions after). Nothing is called done on the second label until it ran on the arm.

## 3. Ground rules for builders

- Nothing outside `rplat.adapters` imports a vendor SDK. Heavy deps (torch, lerobot, skypilot, opcua) are optional extras, lazy imported.
- Default stack runs on one machine, offline: SQLite, local blob dir, local training, MuJoCo on CPU.
- System 0 is platform code. One audited write boundary to the robot. No model, adapter or agent reaches the bus any other way.
- Every number has lineage: station snapshot, dataset revision, checkpoint, trial plan.
- A check blocks at the point of use, it does not just log. Missing evidence fails closed.
- Revisions are write-once. Nothing is mutated in place. Derivations record source hash and operation.
- Agents use the same API as people and cannot touch the fence: eval set, judges, thresholds, safety limits, reset and verify code, their own budget.
- Test first per module. Every slot has a conformance test every adapter must pass.
- No em dashes anywhere. Commit only when asked.
- Rules as checks (Chi, 2026-12-14): a rule a machine can check lands as a type, a lint or a test, never as prose in an instructions file. `AGENTS.md` keeps only what a check cannot catch.
- A builder reads its own section of `docs/build-plan.md`, not this whole file.

## 4. Gaps between the spec and the current scaffold

Found by reading `src/rplat/` against the proposal. All fixed in Wave 0, before any parallel work.

| Area | Now | Spec needs |
| --- | --- | --- |
| Raw data | one `.npz` per episode | MCAP per session, immutable, every stream with its own timestamps. npz becomes a derived training cache only |
| Index | SQL rows only | Parquet tables for session, episode, stream, label, event |
| Per frame | `t`, joints, action, raw_action, 4-value source | capture, receive and write time per stream; commanded and applied action; control source (policy, human, scripted skill, planner, safety override); intervention phase (autonomous, takeover start, correcting, handback, plus pause and blend); chunk provenance (model call id, offset in chunk) |
| Per episode | outcome, labels, IC | task version, trial plan id, rights and provenance, allowed exports, validity flags that survive derivations |
| Per session | snapshot, checkpoint | normalization stats id, inference config, planner and tool versions, event log |
| Slots | robot, policy, planner, simulator, trainer, blob, meta, metrics, line_io, renderer | add sensors (ModalitySpec), teleop device, skills, data source, pipeline step, compute (split from trainer), judge. Every slot gets a capabilities manifest |
| Policy contract | `act()` returns one joint vector | observation spec, action spec (space, reference, rotation form, frame), action chunks with timing, norm stats as a versioned artifact, execution settings stored with the checkpoint |
| Robot contract | absolute joint position, leader arm baked in | equipment profile (joints, limits, control modes, rates, serials). Leader arm moves to the teleop slot so keyboard, gamepad and VR are equal citizens |
| Safety | joint limits, step, velocity, watchdog, e-stop | plus workspace limit, optional force limit, stop latch, motion gate, physical-presence start token, verified torque-off |
| Scoping | Site | workspace and project on every record, so outside users are a feature |
| Registry | hard-coded module list | entry-point discovery so an adapter can live in another package |

## 5. Architecture

### Slots (each: interface, capabilities manifest, conformance test, two adapters minimum)

Rule: at least one adapter per slot runs offline in CI, and at least two exist so the interface is proven, not assumed.

| Slot | CI adapters (no accounts) | Real adapters (need hardware, account or extra) |
| --- | --- | --- |
| Robot | `sim6` (SO-101-like MJCF written here), `sim7` (7-DOF, different action space), `replay` | `so101` (Feetech bus) |
| Sensors | sim camera, synthetic depth, joint state | UVC camera by unique id, depth, force and torque |
| Teleop | keyboard, scripted expert, sim leader | SO-101 leader with auto-sync, gamepad |
| Policy | `scripted`, `bc_mlp` (numpy), fake remote server | `lerobot` (ACT, SmolVLA, Diffusion), `openpi` client, `gr00t` client, generic `http` |
| Planner | `none`, `rule`, fake LLM | `local_vlm` (OpenAI-compatible endpoint), `frontier` (Claude, GPT, Gemini) |
| Skills | scripted moves, policy-as-skill | motion planner skills |
| Simulator | `mujoco`, `kinematic` (pure numpy, fast tests) | MuJoCo Warp, Isaac Lab (needs an NVIDIA box) |
| Renderer | MuJoCo renderer, flat-shaded numpy | Gaussian splat, full path: guided capture, camera poses, splat training on the GPU cloud, alignment to the scene frame, render |
| Data source | teleop, autonomous rollout, sim generator, watch mode, LeRobot dataset import | UMI, egocentric video |
| Pipeline step | integrity gate, trim idle, curate, mix, stats, split | any new step is config |
| Trainer (method) | `bc` fine-tune, DAgger weighted, RECAP-lite, residual RL head, distill | `lerobot` trainer, openpi and GR00T trainers |
| Compute (where) | `local` subprocess, `fake_cloud` (cost ledger, failures on demand) | `skypilot`, `hf_jobs`, `ssh` on-prem |
| Judge | sim ground truth, rule judge, human label | VLM judge, value model |
| Blob | local dir, moto S3 | R2, B2, any S3 |
| Meta | SQLite | Postgres (Supabase or any) |
| Metrics | SQLite | ClickHouse |
| Line I/O | fake PLC | Modbus TCP, OPC UA |

### Package layout

```
src/rplat/
  schema/    records (frozen in Wave 0)            slots/     interfaces, manifests, registry
  safety/    System 0, motion gate                 store/     meta, blob, lineage, sync queue
  data/      MCAP, Parquet index, integrity gate, revisions, derivations, exports, stats
  adapters/  one subpackage per slot
  station/   agent: discovery, snapshot, health, control loop, chunk executor, offline buffer
  rescue/    takeover state machine, queue, monitors, failure judge, escalation ladder
  eval/      trial plans, stats, regression suite, factory metrics, acceptance report
  improve/   recipes, ladder, stage advisor, training queue, cost ledger, promotion
  twin/      scene.yaml, fidelity levels, system ID, randomization, reproduction, generation
  agent/     cell MCP tool server, planner tiers, permissions, experimenter with fence
  fleet/     sites, templates, cross-site comparison, rollouts, changeover, line kit, packaging
  api/       FastAPI plus web app                   cli.py     `rplat`
tests/       unit, conformance, lessons, e2e
docs/        adr/, agents/, NEEDS.md, runbooks     GLOSSARY.md at the repo root
```

## 6. Lessons carried over as tests

Source: local research notes 14 (132 arms-lab lessons) and 15 (Aftershock v1 audit). Each line below becomes one or more tests under `tests/lessons/`, named after the lesson, so a regression names what it broke.

- **Device identity:** bind by unique id, never OS index. Verify the opened stream against each role's reference image. A missing reference fails.
- **Stream health:** gate fps, repeated frames and frame age at entry, after reopen, under load, and again from the recorded data. Warm-up frames dropped. Late frames flagged, never fatal.
- **Calibration:** versioned and hashed into the snapshot. Span check before accept. Device memory compared with file at every run entry. Mismatch blocks, with one-click restore. Register writes are transactional and read back.
- **Camera bundle:** reference, intrinsics, extrinsics, exposure and geometry state as one versioned object. A reference refresh can never clear a stale state.
- **Snapshot impact:** when a snapshot changes, list every dataset, fit and conclusion that depended on it.
- **Exceptions:** a skipped check is a structured record with who and why, and it excludes the run from clean comparisons.
- **Frame provenance:** control source and phase on every frame. Pause, sync, blend and rewind frames never train. The standard intervention flag survives every derived view.
- **Actions:** commanded and applied stored separately.
- **Datasets:** immutable revisions, locked held-out set, the gate fails if training data contains eval episodes. Stats recomputed from the pinned training episodes and verified in use. Model-free loader audit.
- **Validity:** invalid, test-only and forced-handoff episodes are flagged and refused by the split. Ambiguous ones go to review, nothing guesses.
- **Preflight before spend:** smoke-load model, processor and tokenizer; fail on silent fallback init; check gated repos, tokens and dataset revision; show cost and require a yes.
- **Training jobs:** checkpoints mirrored during the job, resume by default, every paid resource tracked to termination, leftovers alert, estimates from measured throughput and labeled as such, actual cost logged against a cap.
- **Checkpoint artifact:** execution settings (horizon, ensembling, blending, cadence) live with the checkpoint and are verified at start. Latency benchmarked on the target host before rollout. Warm-up before start. Policy state reset at every episode and handoff.
- **Eval:** frozen trial plan, paired and interleaved, same initial conditions, alternating order. A comparison spec is machine-checked before jobs and against results. Intervals always shown; under-powered results labeled exploratory. Offline metrics are a screen, never a ranking. Selection data, threshold-fitting data and scoring data are separate sessions.
- **Start pose:** auto-home, start-pose gate at record and rollout, rollout start derived from training data.
- **Coverage:** live coverage map; every eval placement tagged in or out of training support.
- **Takeover:** follower holds, leader driven to follower pose, matched cue, release after 1 s, blend over 0.5 s, tolerance not exact match, every transition time-bounded and naming what timed out. A flag disables leader drive. Hands-free operator flow, labels after the episode. Per-episode crash-safe commit and resume.
- **Motion safety:** one write boundary with a stop latch. Abnormal exit means hold with torque on and send nothing. Torque-off only at a verified safe pose. Moves have measured postconditions. Step and velocity limits apply to model output, not just scripts (Aftershock dropped this). Watchdog is mandatory (Aftershock removed it).
- **Agent motion:** agent-authored motion is a reviewed, hashed artifact bound to station and calibration. Motion needs a person's start at the bench. Agents get a separate logged control channel with a fixed verb set. Dry-run is a tested contract with I/O tripwires.
- **Sim:** every scene value has a source tag. Three evidence gates in order: geometry, contact, image equivalence. Every sim verdict carries its validity scope. Watchdog on every sim. Assets pinned and hashed. Oracle-state ablation available. Generated action distributions compared with real demos before use. "Too good to be true" check.
- **Baselines:** scripted baseline first on every task; trivial detector beside any learned one; ACT beside any VLA.
- **Generality:** no fixed fps, joint count, arm model, action space, gripper position, single arm per station, single station per task, cloud-required control, or vocabulary locked in DB constraints (all Aftershock v1 blockers).
- **Privacy:** private by default, no public ports, station state backed up as private versioned artifacts.

## 7. Workstreams

The lanes below say who owns which directories. The PR-by-PR breakdown, cut as vertical slices, is `docs/build-plan.md`, and it wins where they differ.

Each lane owns its directories, so parallel agents never write the same files. Schema and slot changes after Wave 0 go through the lead as a change request, never edited in a lane.

| Lane | Owns | Delivers |
| --- | --- | --- |
| 0 Contracts (lead, serial) | `schema/`, `slots/`, `GLOSSARY.md` (repo root), `docs/adr/`, `tests/conformance/` | Section 4 fixes, glossary, ADRs, conformance harness, fakes every lane tests against |
| A Data | `data/` | MCAP session writer and reader, ring buffer, Parquet index, integrity gate, revisions and derivations, stats, loader audit, exports (LeRobot v3, GR00T, RLDS), retention rules |
| B Store | `store/`, `adapters/blob`, `adapters/meta`, `adapters/metrics` | lineage and impact queries, workspace scoping, offline sync queue, Postgres and S3 and ClickHouse adapters |
| C Station | `station/`, `safety/`, `adapters/robot`, `adapters/sensors`, `adapters/teleop` | discovery, snapshot, health checks, control loop with jitter measurement, motion gate, async chunk executor, watch mode, offline run, SO-101 adapter |
| D Sim and twin | `adapters/simulator`, `adapters/renderer`, `twin/` | own MJCF arms and cell, `scene.yaml`, L1 to L3 levels, system ID with residuals and held-out check, domain randomization, failure reproduction, co-training generator, evidence gates, capture-to-splat pipeline (capture guide, pose solve, training job through the compute slot, scale and frame alignment against the calibrated cameras, image-equivalence gate per view) |
| E Eval | `eval/`, `adapters/judge` | trial planner, Wilson and paired-difference intervals, sequential test, rule of three, regression suite, factory metrics, judge validation against human labels, acceptance report |
| F Improve | `improve/`, `adapters/policy`, `adapters/trainer`, `adapters/compute` | recipes as config, ladder rungs 1 to 8, stage advisor with guards, training queue, preflight, cost ledger, promotion and auto-restore |
| G Rescue | `rescue/` | takeover state machine, multi-robot queue, three monitors, drift alarm, failure judge and labels, six-step escalation ladder |
| H Agents | `agent/`, `adapters/planner`, `adapters/skills` | per-cell MCP tool server with versioned tools, R0 to R2 permissions, planner tiers, experimenter with fence and budget, grid-search baseline, independent re-run |
| I Fleet | `fleet/`, `adapters/line_io` | sites, templates, cross-site comparison, staged rollouts with canary and rollback, changeover workflow, line integration kit, docker compose on-prem package |
| J App | `api/`, `cli.py` | REST for everything, web app (Station, Define, Collect with coverage map, Rounds, Compare, Rescue, Failures, Experiments, Acceptance, Fleet), `rplat demo` |

## 8. Order of work

Day counts are my estimates for parallel coding agents, not measured.

- **Wave 0, day 1, serial.** Lane 0 only. Glossary (session, episode, snapshot, round, rung, promotion, revision, derivation, trial plan, comparison spec, changeover), ADRs for the hard-to-reverse calls (raw format, action representation, id scheme, scoping, write boundary), schema v1, slot contracts, fakes, conformance harness. Then the schema is frozen.
- **Wave 1, days 2 to 3, parallel.** A, B, C, D (sim robots and cell first), E (stats are pure, no deps). Exit: a scripted policy runs trials on `sim6`, sessions land as MCAP plus index, the integrity gate rejects seeded faults, a paired comparison prints intervals.
- **Proof run, once, after Wave 1.** pstack's `no-prose` skill: the same real tasks run with full instructions, reduced ones and almost none, graded blind. Text that does not help gets deleted (glossary, decision records and `AGENTS.md` included).
- **Wave 2, days 3 to 4, parallel.** F, G, D (twin calibration), J (API and first screens). Exit: one full round in sim by CLI: baseline, collect, gate, train, A/B, advisor verdict, promote.
- **Wave 3, days 4 to 5, parallel.** H, I, J (remaining screens). Exit: experimenter runs a fenced round and is beaten or not by the grid search; a rollout canaries to a second sim station and rolls back on a seeded regression.
- **Wave 4, day 6.** Integration, the end-to-end demo, fault-injection pass, `docs/NEEDS.md`, runbooks for the bench session.
- **Bench track, alongside Waves 1 to 4, through the Arm Lab agents.** Read-only first (discovery, snapshot, calibration check, stream health), then motion with a person at the arm: takeover with leader sync, one real round. Each session has a written runbook. When the second SO-101 arrives it becomes a second real station: template reuse, cross-station comparison and a real canary rollout.

## 9. Done means

Sim-proven, all offline, all in `uv run pytest` plus `rplat demo`:

- Conformance green for every slot and every CI adapter; real adapters skip with the unmet requirement named.
- All lesson tests green.
- **v0 equivalent:** on `sim6`, a task goes from baseline to a statistically confirmed gain, every number traceable to snapshot, revision, checkpoint and plan.
- **v1 equivalent:** the same task moves to `sim7` and to a second policy adapter with config changes only. A seeded stuck episode is caught by a monitor, rescued through the console, and the takeover frames train. An L2 twin is calibrated against a "real" sim with hidden parameters and reports its residual. The network is cut mid-session and the station keeps running, then syncs.
- **v2 equivalent:** ten sim stations across two sites from one template, cross-site comparison, staged rollout with canary and automatic rollback, RECAP-lite and residual RL recipes run, line signals drive cycle start and done through the fake PLC, exports load in a LeRobot dataset reader.
- **Fence:** tests where an agent tries to edit the eval set, a judge, a threshold, a safety limit and its budget all fail closed and are logged.
- `docs/NEEDS.md` lists everything that needs hardware, a credential or money, with the exact switch.

Hardware-proven is tracked separately and starts at zero.

## 10. Verify before building (primary sources)

Short research tasks in Wave 0 so no lane builds on memory:

- LeRobot dataset v3 on-disk layout and the intervention flag convention.
- openpi and Isaac-GR00T serving protocols (transport, message shape, chunk format).
- Feetech STS3215 bus protocol and which library to wrap.
- STEP sequential test (Snyder et al., RSS 2025): is there reference code, and is it practical to implement here. Fallback: a standard sequential probability ratio test.
- SkyPilot and HF Jobs launch and cost APIs.
- Gaussian splat tooling: which open trainer and pose solver to wrap, their licenses, and whether they run on Apple silicon or need the GPU cloud.
- MCAP schema choice for images and joint state so Rerun and Foxglove open our logs unchanged.

## 11. Risks

- **Breadth over depth.** Ten lanes in six days gives working paths, not polish. Counter: the sim exit tests in section 9 are the bar, and fault injection in Wave 4.
- **Sim hides hardware truth.** Timing, USB, permissions and servo lag only show on the bench. Counter: bench runbooks, and the lesson tests encode what bit before.
- **Contract churn.** A late schema change breaks every lane. Counter: Wave 0 is serial and includes a hand-run round through the records before the freeze.
- **Fakes drift from real services.** Counter: each real adapter runs the same conformance test the moment its credential exists.
- **Over-building** (the proposal's own top risk for an internal tool). Chi chose full scope knowingly. Counter: after the first real station, anything unused in two deployments gets deleted.

## 12. Needs Chi

Nothing here blocks the sim build. Recommendations first.

- **Go, and how:** multi-agent run in worktrees, one lane each, lead merges per wave. Needs an explicit opt-in because it spends a lot of tokens.
- **`lerobot` as an optional dependency** for the real policy, trainer and SO-101 adapters. Recommend yes: "from scratch" was about Aftershock and arms-lab code, and LeRobot is the mature upstream.
- **Accounts:** set up now, before the build (Chi, 2026-12-13). Supabase, Cloudflare R2, one GPU cloud, Hugging Face token, Anthropic API key. Chi does sign-in, password and card; the rest is scripted.
- **Second adapter first (real, not sim):** recommend policy via openpi, since dataset and model glue is the most reported pain in the proposal's issue count.
- **Second arm:** settled, another SO-101 (Chi, 2026-12-13). It proves multi-station and fleet on real hardware. It does not prove hardware agnosticism, since it is the same arm; `sim7` carries that until a different real arm shows up.
- **Bench:** Yusuke's Arm Lab station, driven through the Arm Lab agents. Need Yusuke's OK on bench hours and who gives the start.
- **"Concrete need" for outside users:** suggest a named team, a task we can scope, and their own station. Not needed for the build.
- **Splat twins:** settled, full capture-to-splat path is in scope (Chi, 2026-12-13). Sim-proven on a rendered sim scene; real proof needs a filmed capture of the bench and a GPU job.
- **Proposal doc:** its "Build versus reuse" and roadmap durations are stale against your decisions. Say the word and I will lay the fixes as suggestions.
