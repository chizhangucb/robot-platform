# rplat

The language of the robot deployment platform: getting a learned policy onto a real station, measuring it honestly, and improving it round by round.

## Language

### People and access

**Workspace**:
The space that owns a set of sites, stations, data and results. Every record belongs to exactly one.
_Avoid_: Org, tenant, account, project

**Member**:
A person or agent that has been added to a workspace.
_Avoid_: User (a user is anyone with a login, member or not)

**Role**:
What a member may do in one workspace: Operator, Engineer or Admin. A member can hold several, and they add up.
_Avoid_: Permission level, tier

**Operator**:
A member who runs sessions on the stations they are assigned to.
_Avoid_: Teleoperator, pilot

**Engineer**:
A member who views everything, runs training and comparisons, and runs anything in simulation.
_Avoid_: Developer, researcher

**Admin**:
A member who adds members, sets roles and assigns stations.
_Avoid_: Owner, superuser

**Local owner**:
Whoever owns a plain local home (default local config, nobody signed in). Counts as the Admin of its local workspace, `ws_000000000000000a`, and of no other workspace, so it can decide a licence there. Signed in, the signed-in member decides instead. Only the system picks it, judged by the home that holds the data and only with no login state of any kind; a caller that names it is refused.
_Avoid_: Local user, root, default member

### Places and hardware

**Site**:
A physical location that holds stations.
_Avoid_: Lab, factory, location

**Station**:
One robot cell: its arm or arms, sensors, teleop device and the computer that runs them.
_Avoid_: Cell, robot, rig, bench

**Station snapshot**:
A frozen, hashed record of a station's devices, calibration and camera state at one moment.
_Avoid_: Config, setup, state dump

**Template**:
A station definition that new stations are created from.
_Avoid_: Blueprint, preset

**Slot**:
A named place where an interchangeable part plugs in, such as robot, policy, simulator or storage.
_Avoid_: Plugin point, provider, backend

**Adapter**:
One concrete part that fills a slot.
_Avoid_: Driver, plugin, integration

**Capabilities manifest**:
An adapter's own statement of what it supports.
_Avoid_: Feature flags, spec sheet

### Work and data

**Task**:
A named job the station should do, with its success rule. Versioned.
_Avoid_: Skill, job, mission

**Initial condition**:
The starting arrangement of the scene for one attempt.
_Avoid_: Setup, placement, reset pose

**Session**:
One continuous run on one station under one snapshot. It holds episodes.
_Avoid_: Run, recording

**Episode**:
One attempt at a task, from start pose to outcome.
_Avoid_: Trial (a trial is a planned, scored episode), demo, rollout

**Control source**:
Who produced a frame's action: policy, human, scripted skill, planner or safety override.
_Avoid_: Mode, driver

**Takeover**:
A person taking control from the policy mid-episode and handing it back.
_Avoid_: Intervention (the frames it produces), rescue (the wider workflow), override

**Takeover phase**:
Where a frame sits relative to a takeover: autonomous, takeover start, correcting, handback, or a pause, sync, blend or rewind frame that training never uses.
_Avoid_: Intervention phase, mode

**Commanded action**:
The action asked of System 0 at one control step, already in the arm's command form.
_Avoid_: Raw action, target

**Applied action**:
The action System 0 actually wrote to the arm at that step, after its limits.
_Avoid_: Executed action, safe action

**Dataset revision**:
A write-once, named set of episodes. A change makes a new revision.
_Avoid_: Dataset version, dataset

**Derivation**:
A dataset revision made from another by one recorded operation.
_Avoid_: Transform, processed copy

**Held-out set**:
Episodes locked away from training and used only for scoring.
_Avoid_: Test set, validation set, eval set

**Lineage**:
The chain from any number back to its snapshot, dataset revision, checkpoint and trial plan.
_Avoid_: Provenance (reserved for data rights), history

**Fence**:
Retention's mark on a raw session it is deleting or has deleted. While it stands, the meta store refuses any new record that depends on the session or its episodes (ADR 0015).
_Avoid_: Lock, tombstone

**Retention lease**:
What a running retention apply holds for its whole run, so another run can tell it is live without guessing: a lock on a lease file on its host and a lease row it renews. A fence's marker is resolved by another run only once its lease is provably gone (ADR 0015).
_Avoid_: PID check, heartbeat

### Models and improvement

**Policy**:
The model that turns observations into robot actions.
_Avoid_: Model (too broad), controller, agent

**Action spec**:
A policy's statement of what its actions mean: named components, the arm each part drives, space, reference, rotation form and frame.
_Avoid_: Action space (one part of it), action config

**Action chunk**:
The next few actions, one per step, returned by one policy call, with the time between steps.
_Avoid_: Trajectory, action sequence, horizon (the chunk's length)

**Policy call**:
One request to a policy and the action chunk it returns. Its id and the offset within the chunk say where each action came from.
_Avoid_: Model call, inference, query

**Planner**:
The model that decides which task or skill comes next.
_Avoid_: Agent, brain, orchestrator

**Planner config**:
One planner set up to run a task: adapter, settings and the skill checkpoints it may call. A trial runs a checkpoint or a planner config.
_Avoid_: Agent config, planner checkpoint

**Skill**:
A reusable motion a planner can call, scripted or learned.
_Avoid_: Tool, primitive, action

**Cell tool server**:
The fixed, versioned tools an agent may call at one cell, each needing a level: R0 observe, R1 plan, R2 act (ADR 0021). Every call is logged.
_Avoid_: Agent API, robot API

**Checkpoint**:
One trained policy, stored with its execution settings.
_Avoid_: Weights, model file

**Recipe**:
A named, configured method for turning data into a checkpoint.
_Avoid_: Pipeline, method, training config

**Rung**:
One step on the ladder of improvement methods, ordered from cheapest to most involved.
_Avoid_: Stage, level, tier

**Round**:
One full pass of collect, check, train, compare and decide for a task on a station.
_Avoid_: Iteration, cycle, sprint

**Promotion**:
Making a checkpoint the one a station runs by default.
_Avoid_: Deploy, release, ship

**Rollout**:
Moving a promoted checkpoint across stations in steps, starting with a canary.
_Avoid_: Deployment, release (and never "rollout" for a single policy run: that is an episode)

**Canary**:
The first station in a rollout, watched before the rest follow.
_Avoid_: Pilot station, beta

### Measuring

**Trial**:
A planned, scored episode that belongs to a trial plan.
_Avoid_: Test, run, eval episode

**Trial plan**:
A frozen list of trials: which checkpoints or planner configs, which initial conditions, in what order.
_Avoid_: Eval config, test plan, benchmark

**Comparison**:
A paired, interleaved result between two checkpoints or planner configs under one trial plan, always shown with its interval.
_Avoid_: A/B test, benchmark, eval

**Judge**:
Whatever decides an episode's outcome: ground truth, a rule, a person or a model.
_Avoid_: Scorer, evaluator, grader

**Sim-proven**:
Shown to work end to end on simulated stations.
_Avoid_: Done, tested, verified

**Hardware-proven**:
Shown to work on a real station in a bench session.
_Avoid_: Done, validated, real-tested

### Simulation

**Twin**:
A simulated copy of a real station, with a stated fidelity level.
_Avoid_: Sim, digital twin, replica

**Fidelity level**:
How closely a twin matches its station, and so what it may be trusted to decide: L1 rough geometry with default physics, L2 scanned geometry with calibrated cameras and measured physics, L3 splat visuals with identified contact and actuator models.
_Avoid_: Quality, tier, realism

### Safety and agents

**System 0**:
The platform's own safety layer between every action and the robot. No model or agent can bypass it.
_Avoid_: Safety module, guard, watchdog (the watchdog is one part of it)

**Write boundary**:
The single audited point where commands reach the robot.
_Avoid_: Bus, driver layer, motor API

**Stop latch**:
A stop that stays stopped until a person clears it.
_Avoid_: E-stop (the physical button), pause

**Motion gate**:
The check that must pass before any motion starts.
_Avoid_: Preflight (that is for spend), interlock

**Start token**:
Proof that a person physically at the station gave the start. Real motion needs one.
_Avoid_: Approval, go signal, confirmation

**Experimenter**:
An agent that proposes and runs rounds by itself, inside the fence.
_Avoid_: Auto-researcher, optimizer, autopilot

**Fence**:
The things an agent can never change: held-out set, judges, thresholds, safety limits, reset and verify code, and its own budget.
_Avoid_: Guardrails, sandbox, permissions
