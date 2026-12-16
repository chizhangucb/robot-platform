# Export timestamps: every exported frame lies in its own export period

Status: proposed (E2 design, CHI-1022). Code follows E1 (PR 105), which owns the export rate.

## Context

An export never resamples: every exported frame is one recorded control step. LeRobot's `timestamp` is `frame_index / fps`, and readers of all three formats step through frames by index at the stated fps (fixed-rate windows, delta indices), so the frame index is the time axis every consumer trains on, even where a format's own time column holds real time (GR00T). What has to be true is how far a frame's real capture time may sit from the time its index claims, and what the export does when a recording breaks that.

Main judges stamps alone (`split_at_gaps` in `src/rplat/data/export/base.py`): it cuts wherever two frames are more than 1.5 periods apart, then refuses a piece in which any frame sits more than one period from `t0 + i * period`, where `t0` is the piece's first frame. CHI-1022 and the PR 75 reviews found it wrong both ways:

- **Off-rate data slips through.** Stated 50 Hz, stamped 31 / 29 ms apart: every 31 ms step is a "gap", so it exports as 11 fragments. Same for a 50 Hz stretch followed by a 30 Hz stretch (rows 9 and 10 below).
- **Honest loaded recordings are refused.** When a late or stalled tick is followed by the loop catching up, the piece is anchored on the late frame, so the on-time frames after it read early, and past a period the drift check refuses the whole export: field episode `ep_mrr2`, 3 of 26 sim6 episodes measured below, rows 6 and 17.
- **What it exports can be a period off, and in pieces for nothing.** A skipped tick right after a late one is under 1.5 periods away, so it is not cut, and every later frame of that piece is exported one tick early: 579 of 1500 frames of a real export at load 67 to 165 (one 232 frame piece spans 1.27 periods), and row 20. Any tick more than half a period late cuts an episode where nothing was lost: 63 pieces from 3 episodes at load 195 to 226, 22 of them one frame long.

PR 75 round 1 tried a schedule grid (lateness spread up to 2 periods, re-anchored at every step over 1.5 periods whose step number did not skip). The re-anchoring let the 31 / 29 ms case through, and a 2 period allowance says nothing about what `frame_index / fps` claims. Round 2 dropped it.

What the control loop guarantees (`src/rplat/station/loop.py`), and main ignores:

- Tick `k` of an episode is due at `t0 + k * period`. `sleep_until` never wakes early, so a tick is never issued early.
- `step - first_step` is the tick index. When a tick ends with the next tick already a period or more overdue, the loop skips the ticks it missed, and the step number skips with them. So a tick always fires less than a period after it is due.
- Every station recording (`rplat run`, collect, takeover) goes through `ControlLoop._episode`: one schedule per episode.
- A frame's stamp is when its command was issued, after the work that comes before the command. So a stamp can be a period or more late without a skip after it, several ticks in a row when that work runs long. The watchdog stops the episode after 0.5 s with no command (station default), so no stall inside a finished episode is longer than that.

So each frame carries two facts: which tick it belongs to (its step number) and when it really happened (its stamp). This decision reads both.

## Decision

### 1. What an exported timestamp means

For every exported episode (a whole source episode, or a piece of one) at export rate `fps`, with `P = 1 / fps`:

> There is one time `grid_t0` such that frame `j`'s real capture time lies in `[grid_t0 + j * P, grid_t0 + (j + 1) * P)`.

Frame `j` was captured during its own export period, the `j`-th after the exported episode starts, and `frame_index / fps` is when that period starts. No two frames share a period, no frame sits in a neighbour's, and frames are never moved, merged or invented. `grid_t0_ns` is written for every exported episode, so the claim can be checked from the export alone.

| format | the frame index means | real capture time | change |
|---|---|---|---|
| LeRobot v3 | `timestamp = frame_index / fps` (LeRobot's own definition) | `time_ns` in `meta/rplat_frames.parquet` | none to columns; the contract now holds |
| GR00T (LeRobot v2.1 layout) | frame order at `fps` in `info.json` | `timestamp`: the observation's real time, seconds from the piece's first frame (NVIDIA's data preparation spec defines it as real time, so it is never synthetic); `capture_time_ns` | none: `timestamp` stays real time, and the grid check applies to it like the others |
| RLDS | step order at `fps` in `rlds_features.json` (rplat's own convention: RLDS defines ordered steps and free metadata, not a rate) | `capture_time_ns` | none |
| `rplat_export.json` | per exported episode: `grid_t0_ns`, `period_ns` | `start_time_ns`, `end_time_ns` | new keys, `gaps` kinds, `excluded` list (section 5) |

**What E2 guarantees, and what it does not.**

- Guaranteed: each exported frame sits in its own period on a grid inferred from the episode's own stamps (`grid_t0_ns`), and within a source episode no kept frame is a period or more later than the least late frame at the stated rate. So `frame_index / fps` is never a period off the frame's real time, relative to that grid.
- Not guaranteed: absolute lateness against the loop's real schedule. The anchor is inferred from the stamps, so a uniform offset is invisible. Steps 0 to 99 stamped `40 + 20 k` ms at 50 Hz show no lateness and export whole (row 26), even if the loop's `t0` was 0 and every command went out two periods late. The frames are still evenly spaced and the contract holds; what is lost is only "how late was the arm". On sim6 the inferred anchor sat 0.0004 to 0.0012 periods after the loop's recorded `t0` (measured below), so loop recordings do not do this in practice. Checking against the `control_loop` event's `t0_ns` is a possible follow-up, not part of E2.

### 2. The rule

Per source episode, over its trainable frames in order (arms already share their control steps). `h` is the episode's stated rate (`nominal_hz`, E1's `recorded_hz`), `P_s = 1 / h`; `P = 1 / fps` is the export period.

1. **Order.** Step numbers and stamps strictly increase. Otherwise refused by name.
2. **Schedule, at the stated rate.** Tick `k_i = step_i - step_0`. Lateness `late_i = (t_i - k_i * P_s - a) / P_s` periods, where `a = min over the episode of (t_j - k_j * P_s)`: the least late frame anchors the schedule, since a loop tick is never early. Every lateness is 0 or more.
   - `late < 1`: on its tick (jitter). Kept, whatever its lateness.
   - `late >= 1`: captured in a later tick's period (a stall: the work before the command ran past a period). **Excluded**: not exported, listed in the manifest with its step and lateness, and the episode is cut there.
   - More late frames than **2 or 10 percent of the episode's frames, whichever is more**: **refused**. The stamps do not keep the stated schedule: another rate, a rate change, a pause the step numbers do not count, step numbers that skip where the stamps do not, or a loop overloaded for a tenth of the episode. The refusal names the episode, how many frames are late and where the first is, the rate the stamps keep, the stated rate, and the way out (trim those steps, or record again).
3. **Gaps, from step numbers.** The episode is cut wherever two kept frames are not on consecutive ticks: a tick the loop skipped (no control step has that number), frames the view dropped (pause, sync, blend, rewind) or an excluded late frame. Never on stamps alone. Each cut is recorded with its kind and how many ticks it spans.
4. **Short pieces.** A piece of fewer than 2 frames is dropped and listed in `excluded` (reason `short`), the same as a stall. E1's importer refuses an episode of fewer than 2 frames (`lerobot_import.py`, "at least two are needed"), so this keeps every exported piece importable and the round trip whole (section 3, row 25). Short drops do not count toward the late share. If no piece of 2 or more frames is left in the whole export, it is refused as today ("no episode has two trainable frames").
5. **The contract, at the export rate and the stated rate.** For each piece, `v_j = t_j - j * P`, `grid_t0_ns = floor(min(v))`, and every `v_j - grid_t0_ns < P`. The same check also runs with `P_s` (the stated rate) when it differs from `P`, because that is the check E1's re-import runs (section 3), so every exported piece passes it by construction. Step 2 does not quite imply step 5 at equal rates: step 2 bounds a piece's exact spread under one period, but `floor` lowers the anchor by up to 1 ns, which can push a frame within 1 ns of the boundary across it. Step 5's own check catches that and refuses; it is not assumed. It binds in practice when E1's `--fps` took a near rate, and it is the net under everything above. Otherwise refused, with E1's way out (derive pieces of at most N frames, N from the measured slip).

**Arithmetic and boundaries.**

- Stamps are integer ns. Periods are exact: `P_s = 10^9 / h` and `P = 10^9 / fps` ns, rationals of the stored rate's exact value (for a float, its exact binary value), never rounded. Every comparison is exact (`Fraction` or integer cross-multiplication), never float.
- Boundaries are half-open everywhere: lateness of exactly 1 period is a stall (excluded), and `v_j - grid_t0_ns` of exactly `P` is refused. A frame exactly one period late has left its own period, so both rules say the same thing.
- `grid_t0_ns` is `floor` of the exact minimum, so the check in step 5 runs against the integer the manifest stores and can be repeated from the export alone (and from a re-import, since moving every stamp by an integer moves the floor with it).
- `period_ns` in the manifest is `round(10^9 / fps)` (Python `round`, half to even), the loop's own rounding. It is for reading; checks use exact `P`.
- The loop schedules ticks at its integer `period_ns`. Against exact `P_s` that drifts under 1 ns per tick (0.00002 periods over a 1500 frame 30 Hz episode). It only matters exactly on a boundary: in row 11, index 31 is exactly one period late with exact `P_s` (a stall, so 32 of 48 late), and 0.99999985 late with an integer one.

Constants: `LATE_PERIODS = 1.0`, `LATE_FREE = 2`, `LATE_SHARE = 0.10` and `MIN_PIECE = 2` replace `GAP_PERIODS = 1.5`.

**Jitter, drift and gaps, in these terms.** Jitter is lateness under a period: kept in place, never a cut. A gap is a tick with no exported frame (skipped, dropped, excluded): always a cut, never bridged. Drift is stamps that leave the stated schedule: every frame after it reads late, so it crosses the share and is refused. A stall is the one thing between: a few frames a period or more late, after which the loop is back on schedule. Those frames are dropped and named, not exported at a time they did not happen, and they do not cost the episode.

**Why these numbers.**

- *One period, not 1.5 or 2.* It is the contract: a frame under a period late is still inside its own tick's period. Half a period would cut honest recordings where nothing was lost (measured: 285 of 19712 frames, 196 of them in one 3000 frame 100 Hz session).
- *Exclude a stalled frame, do not keep or move it.* Kept at its own tick it is labelled a period or more before it happened. Moved to the tick it fell in, it carries the policy row and observation pairing of the tick it was due at, and it can share that period with the catch-up tick the loop issues right after it (1 of the 4 measured stalls). Excluding costs one frame per stall: 4 in 19712 measured frames.
- *A share, not a run length.* Whatever the limit, an excluded frame never breaks the contract: the limit only decides when an episode is too far off its schedule to export at all. A first draft refused 3 late frames in a row, but the loop makes those whenever the work before the command runs past a period for 3 ticks (row 23), and runs touching an episode's start or end cannot be told from drift by shape. Off-schedule stamps make most frames late (49 to 58 percent in rows 9, 15, 16, 22; 29 and 67 in rows 10 and 11). Measured honest episodes had at most 1 late frame each (episodes of 300 to 1500 frames). In a simulation of the loop (`ControlLoop._episode`'s schedule and skip, 20000 overload bursts of 1 to 40 ticks at 0.3 to 3 periods of pre-command work, anywhere in 300 frame episodes), 10 percent refuses 16 percent of bursts (those that left more than 30 of 300 frames late); main refuses 60 percent. The 2 frame floor keeps one stall from refusing a short episode.
- *Drop one-frame pieces.* A one-frame piece has no rate, and E1's importer refuses it, so keeping it would break the round trip. Measured: 20 of 19712 frames, in 7 of 26 episodes (load 12 to 226); main exports them as one-frame episodes.
- *Anchor on the least late frame.* The loop is never early, so this estimates its schedule start (measured: 0.0004 to 0.0012 periods after the loop's recorded `t0`). It is an estimate from the stamps, not the recorded `t0`: a uniform offset goes unseen (section 1, row 26). An import with a frame stamped a period or more early fails closed: every other frame then reads late, past the share (under a period early it only shifts the anchor, row 18).

### 3. With E1's `--fps` and `recorded_hz`

- E1 chooses the export rate and lets `--fps N` take a stated rate within 0.2 percent of N. E2 judges each episode's schedule at its own stated rate (step 2), so a 29.97 Hz loop's jitter is judged against its 29.97 Hz ticks, and the contract at the export rate (step 5).
- A near rate slips `|1 - h / fps|` periods per frame against the export grid, so a piece holds at most about `(1 - lateness spread) / |1 - h / fps|` frames: 999 for a clean 29.97 Hz piece at `--fps 30`, 499 at the 0.2 percent edge, fewer with jitter (row 14). That is E1's "about 1000 frames", now from the contract instead of main's drift check.
- E1's `recorded_hz` per episode and `recorded_rates_hz` stay. `grid_t0_ns` and `period_ns` sit next to them.
- E1 round 1 re-imports keep real capture times relative to each episode's first frame (the import moves the episode to a new base time), state each episode's recorded rate, and number steps consecutively, one imported episode per exported one. E1's importer refuses an episode of fewer than 2 frames, and step 4 means E2 never writes one. Every exported piece already meets steps 2 and 5, and moving all stamps by one constant moves `v` with them, so exporting a re-import gives the same frames and pieces again, each frame at the same offset from its episode's `grid_t0_ns` (the absolute `grid_t0_ns` moves with the base).

**Import side: two changes E2's code makes to E1's importer** (`src/rplat/adapters/data_source/lerobot_import.py`). E1 as written cannot take back everything E2 exports (rows 27, 28). Both changes apply only to rplat-verified timing (E1's verified `capture_time_ns` or side table `time_ns`, and `recorded_hz`). Third-party data with no rplat timing keeps E1's rules unchanged.

- **Grid instead of average spacing.** E1 refuses an episode whose average capture-time spacing is more than 0.2 percent off `recorded_hz`. A short jittery piece fails that honestly: at 50 Hz, steps 0, 1 stamped 0, 39 ms pass E2 (lateness 0.95) but average 25.6 Hz (row 28). For verified timing, re-import instead accepts an episode when every frame meets the step 5 contract at its `recorded_hz`: `P = 10^9 / recorded_hz` exact, `v_j = ns_j - j * P`, anchor `floor(min(v))`, every `v_j - anchor < P`, half-open, exact arithmetic. This replaces the average-spacing check for rplat data; E1's other checks (at least 2 frames, capture times strictly rise, the frames match the verified export) stay. An export written before E2 (`EXPORTER_VERSION` 1, main's drift rule) whose piece breaks the grid is refused at import with the frame named, fail closed; re-export it at version 2.
- **Time from ns, float column only non-decreasing.** GR00T's `timestamp` is float32 real seconds, so distinct ns can collapse: stamps 0, 39 999 999, 40 000 000 ns pass E2 (lateness under 1) and become float32 `[0, 0.04, 0.04]`, which E1 refuses as not increasing (row 27). With verified capture ns present, re-import takes time from the ns (it already does) and the float `timestamp` column only has to be non-decreasing, both as read and after rounding to ns, not strictly increasing. Without verified ns, today's strict rule stays, since the float column is then the only time there is.

### 4. ADR 0008's "resampled" line

ADR 0008 says "Time is resampled to the export fps (LeRobot time is `frame_index / fps`, note 01)". Nothing has ever resampled. This PR replaces that sentence with one that is true on main and after E2: time is not resampled, each exported frame is one recorded control step, and this ADR says what `frame_index / fps` claims about its capture time. E1's amendment (PR 105) calls the old sentence stale; once both merge, that note can go (one line, whichever lands second). Resampling stays a derivation of its own (CHI-979): it would export actions the arm never applied.

### 5. What changes in code (for the builder)

- `base.py`: `split_at_gaps` becomes the rule above. It needs, per source episode, the trainable frames' step numbers (already in `EpisodeData.step`) and the window's raw step numbers (`view.source.tracks(...)`), to tell a skipped tick from a dropped frame. `_drift_cause` becomes the step 2 and step 5 refusal texts. Module docstring rewritten.
- Manifest: per exported episode `grid_t0_ns` and `period_ns`; each `gaps` entry gains `kind` (`skipped`, `dropped`, `late`, `short`) and `ticks`; a new top-level `excluded` list (episode, step, `time_ns`, `reason` `late` or `short`, lateness in periods); the `timing` text. `EXPORTER_VERSION` becomes `"2"`.
- `gr00t.py`, `rlds.py`, `lerobot_v3.py`: no column changes. GR00T's `timestamp` stays real seconds from the piece's first frame.
- `adapters/data_source/lerobot_import.py` (E1's importer): the two import-side changes in section 3, for verified rplat timing only. The grid check reuses the exporter's step 5 function, so export and import cannot drift apart.
- Step numbers must mean ticks for every writer of control steps. The loop's do. `data/source_ingest.py` (imports), `twin/generate.py` and `adapters/data_source/_recorded.py` number frames consecutively, which is right only while their stamps have no skipped tick in them: a copy of a loaded recording renumbered that way is refused by step 2 (row 22). The builder checks each and says which holds.
- No frozen contract changes (`SCHEMA_VERSION`, `SLOTS_VERSION`, `SYSTEM0_API_VERSION`).

## Measured on sim6

Real `rplat run --station sim6 --policy scripted` sessions, each in its own throwaway `RPLAT_HOME` under `.tmp/`, read back from the sealed files. The Mac's 1 minute load was whatever other agents made it (12 cores); it is given before and after each run. Lateness is against the loop's recorded `t0` and in periods of the stated rate. "Main" pieces are what main's exporter makes (checked once against the real CLI: 63 pieces from 3 episodes for the r1 50 Hz session).

| session | load before / after | episodes | frames | ticks skipped | lateness p50 / p99 / max | frames 0.5 to 1 late | frames 1+ late | main | E2 |
|---|---|---|---|---|---|---|---|---|---|
| 30 Hz | 89 / 67 | 3 | 900 | 0 | 0.002 / 0.54 / 0.70 | 7 | 0 | 8 pieces | 3 pieces |
| 50 Hz | 67 / 165 | 3 | 1500 | 49 | 0.003 / 0.76 / 10.08 | 22 | 1 | 25 pieces (4 one-frame); 579 frames at an index that is not their tick, one 232 frame piece spans 1.27 periods | 17 pieces, 1 excluded, 3 dropped as one-frame pieces |
| 50 Hz | 195 / 226 | 3 | 3000 | 127 | 0.003 / 0.79 / 2.69 | 37 | 1 | 63 pieces (22 one-frame) | 32 pieces, 1 excluded, 12 dropped as one-frame pieces |
| 30 Hz | 226 / 82 | 3 | 1800 | 0 | 0.002 / 0.004 / 0.60 | 1 | 0 | 3 pieces | 3 pieces |
| 50 Hz | 82 / 36 | 3 | 3000 | 1 | 0.003 / 0.01 / 0.53 | 1 | 0 | 5 pieces | 4 pieces |
| 30 Hz | 36 / 22 | 3 (1 ended by the watchdog, 0.503 s stall) | 1712 | 19 | 0.002 / 0.43 / 0.86 | 7 | 0 | 8 pieces (2 one-frame); 36 frames off their tick | 6 pieces, 1 dropped as a one-frame piece |
| 50 Hz | 22 / 15 | 3 | 3000 | 6 | 0.003 / 0.28 / 1.15 | 7 | 1 | **1 episode refused** | 8 pieces, 1 excluded |
| 30 Hz | 15 / 14 | 3 | 1800 | 4 | 0.002 / 0.39 / 1.05 | 3 | 1 | 6 pieces | 5 pieces, 1 excluded |
| 100 Hz | 14 / 12 | 2 | 3000 | 41 | 0.007 / 0.89 / 0.99 | 196 | 0 | **both episodes refused** | 36 pieces, 4 dropped as one-frame pieces |

Totals: 26 episodes, 19712 frames, 247 skipped ticks. 285 frames sat half a period or more late, 4 a period or more (each alone: no two in a row). Main refuses 3 of the 26 honest episodes; E2 refuses none, excludes 4 late frames and drops 20 frames that were one-frame pieces (19688 export). Every lateness is 0 or more, and the least late frame of each episode sits 0.0004 to 0.0012 periods after the loop's recorded `t0`. The 4 stalls: 10.08 periods late (next frame on tick +18), 2.69 (+5), 1.05 (+4), and 1.15 with the next frame on the very next tick, 0.53 periods later, inside the same period.

Read off: the median tick is 0.002 to 0.007 periods late at every load here; load moves the tail. Ticks run up to just under a period late and catch up, which main cuts (and at 100 Hz refuses) and E2 keeps whole; now and then a tick stalls for several periods and the loop skips the ticks it missed, which costs E2 one frame. None of these runs had load under 12 (other agents kept the Mac at 12 to 226); the low-load figure is CHI-1022's: lateness spread 0.014 periods at load about 6, then 0.98 at 13 to 30 and 1.99 to 4.13 at 35 to 54. A first attempt at load 17 never opened its episode: the watchdog stopped it after a 0.679 s stall.

## Worked table

Computed with a reference model of both rules in exact arithmetic (the builder's tests pin the same outcomes on the real exporter). 50 Hz stated and exported unless the row says otherwise; "late x" is x periods after the frame's tick.

| # | input | E2 | why | main today |
|---|---|---|---|---|
| 1 | 100 frames on schedule | export, 1 piece | all on their ticks | export, 1 piece |
| 2 | 30 Hz, 300 frames, three ticks late 0.70, 0.54, 0.30 (measured at load 89) | export, 1 piece | jitter: each under a period | export, 3 pieces (cut at the two late ticks, nothing lost) |
| 3 | one tick 0.95 late, then on time | export, 1 piece | jitter | export, 2 pieces |
| 4 | Codex catch-up: stamps 0, 32, 64, 68, 88 ms, then every 20 ms, consecutive steps, 60 frames | export 59 frames, 2 pieces; step 2 excluded | step 2 is 1.2 late, alone: a stall; steps 3 on are back on schedule | export 60 frames, 3 pieces, labels up to 0.8 periods off |
| 5 | one tick skipped (step number skips), all on time | export, 2 pieces | a gap | export, 2 pieces |
| 6 | stall: step 50 issued 10.08 late, loop skips 9 ticks, next frame 0.34 later | export 99 frames, 2 pieces; step 50 excluded | stall alone; the rest on schedule | **refused** (drift 1.08 periods) |
| 7 | two stalls back to back (1.3, 1.2), then 0.25 | export 98 frames, 2 pieces; 2 excluded | 2 late, under the limit | **refused** |
| 8 | three late in a row (1.3, 1.25, 1.2) | export 97 frames, 2 pieces; 3 excluded | 3 late of 100, under 10 | refused |
| 9 | Codex alternating: 20 steps 31 / 29 ms apart inside 100, consecutive steps | **refused**: 58 of 100 late, first at step 42 | the stamps leave the 50 Hz schedule for good | export, **11 fragments** |
| 10 | 20 steps at 50 Hz then 10 at 30 Hz, consecutive steps | **refused**: 9 of 31 late, first at step 22 | a rate change | export, **11 fragments** |
| 11 | stated 30 Hz, stamped 32 Hz, 48 frames | **refused**: 32 of 48 late, first at step 0 (index 31 is exactly 1.0 late: a stall) | another rate (the early frames read late against the last ones) | refused |
| 12 | 29.97 Hz at `--fps 30`, 900 frames, clean | export, 1 piece | step 5 spread 0.90 periods | export |
| 13 | 29.97 Hz at `--fps 30`, 1200 frames | **refused**: spread 1.20 periods; way out: pieces of at most 999 frames | the contract at the export rate | refused |
| 14 | as 12, plus frame 890 0.2 late | **refused**: spread 1.09 periods | jitter eats into the near-rate allowance | refused |
| 15 | step numbers skip 2 at step 50, stamps do not | **refused**: 50 of 100 late, first at step 0 | step numbers and stamps disagree | export, 1 piece |
| 16 | stamps jump 2 s at frame 50, step numbers do not | **refused**: 50 of 100 late, first at step 50 | a pause the step numbers do not count | export, 2 pieces |
| 17 | stall 4.13 late (the top of CHI-1022's load 35 to 54 range), loop skips 3 ticks | export 99 frames, 2 pieces; 1 excluded | stall alone | **refused** (drift 1.13 periods) |
| 18 | one frame stamped 0.6 early (an import, never the loop) | export, 1 piece | the anchor moves to it; every other frame reads 0.6 late, under a period | export, 2 pieces |
| 19 | pause: the view drops steps 40 to 59 | export, 2 pieces; gap `dropped`, 20 ticks | a gap | export, 2 pieces |
| 20 | Codex skip catch-up: step 23 lands 80 ms after step 20 (ticks 21, 22 skipped), step 24 1 ns later | export 99 frames, 2 pieces; step 23 excluded | step 23 is 1.0 late: a stall | export 100 frames, 2 pieces; the second piece is anchored on step 23, so every frame after it is labelled **1.0 period** early |
| 21 | one tick 0.999 late | export, 1 piece | under a period | export, 2 pieces |
| 22 | a dropped tick faked by the clock alone: one 40 ms step, consecutive step numbers | **refused**: 49 of 100 late, first at step 51 | the loop never records this (it skips the step number) | export, 2 pieces |
| 23 | the loop itself (simulated): 3 ticks spend 25 ms before the command and 5 after, then 0.05 ms | export 97 frames, 2 pieces; steps 40, 41, 43 excluded, tick 42 skipped | 3 late, under 10 | export, 2 pieces, labels up to 1.0 period off |
| 24 | as 23 for 15 ticks | **refused**: 15 of 100 late, first at step 40 | over a tenth of the episode stalled | refused (drift 7.0 periods) |
| 25 | Codex singleton: steps 0, 2, 3 stamped 0, 40, 60 ms | export 2 frames, 1 piece; step 0 dropped (`short`) | tick 1 skipped leaves step 0 alone; E1's importer refuses a one-frame episode | export 3 frames, 2 pieces, one of them a single frame |
| 26 | Codex offset: steps 0 to 99 stamped `40 + 20 k` ms | export, 1 piece, no lateness | the anchor is inferred: a uniform offset (every command 2 periods late against a loop `t0` of 0) is invisible, by design (section 1) | export, 1 piece |
| 27 | Codex float32 collapse: GR00T, steps 0, 1, 2 stamped 0, 39 999 999, 40 000 000 ns | export 3 frames, 1 piece; GR00T `timestamp` float32 `[0, 0.04, 0.04]` | lateness under 1 for each; re-import takes time from `capture_time_ns`, and the float column need only be non-decreasing (section 3). E1 as written refuses it | export, 1 piece |
| 28 | Codex short jitter: steps 0, 1 stamped 0, 39 ms | export 2 frames, 1 piece | lateness 0.95; re-import checks the grid at `recorded_hz` (passes) instead of average spacing (25.6 Hz, which E1 as written refuses) | export, 1 piece |

## Tests a builder must write

Each through `export_revision` in all three formats unless it says otherwise, with sessions whose step numbers behave as the loop's do: a dropped tick skips its step number. The test helpers that fake a dropped tick by moving the clock alone (`clock_with` with consecutive steps) describe a recording the loop never makes and are now refused (row 22): those tests move to `record_shaped(..., shift=...)`.

1. Every row of the worked table, its decision, frame and piece counts, and for refusals the named step and rate. Plus the 4 measured stall shapes: 10.08 late with the next frame 18 ticks on, 2.69 with 5, 1.05 with 4, and 1.15 with the next tick 0.53 periods later.
2. The contract on every successful export: for every exported episode, every frame's real time (side table `time_ns`, GR00T and RLDS `capture_time_ns`, integer ns) lies in `[grid_t0_ns + j * P, grid_t0_ns + (j + 1) * P)` with `P = 10^9 / fps` exact (`Fraction`, from the export's `fps`), not the rounded `period_ns`. Checked on the integer ns columns, never on float32 `timestamp`. Every exported episode has at least 2 frames. One helper, run after every export test in `tests/data/` that makes one.
3. The boundaries, in exact arithmetic: a frame `0.999` periods late is kept; at 50 Hz (`P = 20 000 000` ns, so integer stamps hit it) one exactly `1.0` late, then an on-time catch-up, is excluded; row 11's index 31, exactly one period late at 30 Hz, is excluded (32 of 48, not 31); 10 late frames of 100 export and 11 refuse; 2 late frames of 5 export and 3 refuse. Short pieces: row 25 (steps 0, 2, 3) exports steps 2 and 3 and lists step 0 as `short`; a one-frame episode next to a longer one is dropped and listed; an export where no piece of 2 frames is left is refused as today.
4. Late, gap, stall and short outcomes are recorded: `gaps` entries with `kind` and `ticks`, `excluded` with step, `reason` (`late`, `short`) and lateness, `grid_t0_ns` and `period_ns` per episode; `EXPORTER_VERSION` is `"2"`.
5. Time columns, with their storage precision: LeRobot v3 `timestamp` equals `np.float32(frame_index / fps)` bit for bit (computed in float64, then cast), not the exact rational. GR00T `timestamp` stays real time and equals `np.float32((capture_time_ns - capture_time_ns[0]) / 1e9)` per piece. `time_ns` and `capture_time_ns` are integer ns, unchanged from the recording. No contract check reads a float32 column.
6. E1: a clean 29.97 Hz piece at `--fps 30` exports at 999 frames and refuses at 1001 with the way out (1000 sits exactly on the boundary: with exact stamps it is refused, with integer ns stamps rounding decides, so the test stays off it); 49.9 Hz at `--fps 50` exports at 499 and refuses at 501; jitter shortens it (row 14).
7. Round trip: export, re-import (E1 round 1 path, both LeRobot and GR00T), export again: same frames, same pieces, and every frame at the same offset from its episode's `grid_t0_ns` (the absolute value moves with the import's base time). Include row 25's shape: the re-import accepts every exported piece by default, with no episode refused for having fewer than 2 frames.
8. Live proof (standing orders, not a unit test): record sim6 sessions at load, export them on main and on the branch, and paste per episode the pieces, excluded and dropped one-frame frames, and refusals, with the load, as the table under Measured does. Every honest episode under the late share must export: none refused for jitter, a short stall, skipped ticks or one-frame pieces. Overload past the share is refused on purpose (row 24); if a live run hits it, paste the refusal with its count and load. Test 2's check must pass on every export.
9. Re-pinned old tests: the round 2 Codex probes (`AS_MAIN` in `test_export_rate_timing.py`) move to E2's outcomes (rows 4, 9, 20); `test_late_ticks_and_dropped_ticks_on_the_loop_grid_still_export` and the dropped-tick tests skip step numbers; `test_export_round2.py` and `test_export_round3.py` drift tests keep their refusals with the new texts.
10. Refusal texts name the episode (and its captured source for a derived one), the step range, the measured rate and the way out, and nothing is written.
11. Import grid rule (verified rplat timing): row 28 exports and re-imports with the same frames, where E1's average-spacing rule refused it; a verified episode with a frame a full period off its grid at `recorded_hz` is refused with the frame named; the 1 ns floor edge (step 5) gives the same verdict on export and import; a third-party dataset with no rplat timing is still judged by E1's average-spacing rule, unchanged.
12. Import float column (verified rplat timing): row 27 as GR00T exports with equal float32 timestamps and re-imports with all 3 frames and their exact `capture_time_ns`; the same equal floats in a dataset with no verified ns are still refused as not increasing; a decreasing float column is refused either way.

## Considered options

- **Keep main's rule.** Wrong both ways, as above.
- **A run limit (this design's first draft: refuse 3 late frames in a row, or 3 at an episode's start or end).** The loop makes such runs whenever the work before the command runs past a period for 3 ticks (row 23, found by the Grok self-check), and at an episode's edges the shape is the same as drift: the edge variant refused 67 percent of simulated overload bursts that reach an episode's end, against main's 16.
- **PR 75's grid (2 periods of lateness, re-anchored at uncounted gaps).** Re-anchoring is the hole the alternating case went through; one schedule per episode closes it. Two periods also break the contract.
- **Keep a stalled frame at its own tick.** Labels it a period or more before it happened.
- **Move a stalled frame to the tick it fell in.** Misdates its action (it is the row due at its own tick) and can collide with the catch-up frame (1 of 4 measured stalls).
- **Refuse any episode with a stalled frame.** Refuses honest loaded recordings (4 of 26 measured episodes) to save one frame each.
- **Half a period as the late limit.** Cuts episodes where nothing was lost.
- **Keep one-frame pieces.** E1's importer refuses an episode of fewer than 2 frames, so the round trip breaks (row 25).
- **GR00T `timestamp` as `frame_index / fps`.** An earlier draft of this ADR. NVIDIA's GR00T data preparation spec defines `timestamp` as the observation's real time, so a synthetic value would mislabel it. The grid check makes the real time and the index agree to within a period instead.
- **Resample.** Not an export's job (ADR 0008, CHI-979).

## Consequences

- Loaded recordings export whole between real gaps: fewer, longer pieces, none refused for jitter or a short stall.
- Off-schedule recordings are refused instead of cut into fragments.
- A stalled frame, or a frame left alone between gaps, is not in the export; the manifest names it.
- Exports of the same revision change shape (fewer pieces, an excluded frame or two), hence `EXPORTER_VERSION` 2.
- BC's `export_view` (`src/rplat/improve/checkpoint.py`) trains frames in order at `rate_hz` without looking at stamps; the same contract applies there and is a follow-up.

## Open questions

- **The late share (10 percent).** It is the only number here that is policy, not the contract: every exported frame meets the contract at any share. Lower refuses more honest overload (simulated: 16 percent of bursts at 10); higher lets more off-schedule data through as an episode with holes. Recommended: 10 percent plus 2 frames. No measured honest episode came near it (1 late frame per episode at most).
- **Skipped ticks.** Should an export also refuse an episode that lost many ticks the loop skipped, such as the measured one at load 195 to 226 that missed 92 of 1092 (8 percent)? Recommended: no. Skips are recorded, every exported frame is on its tick, and the loss is named per episode; whether such data is worth training on is a curation choice (a recipe filter), not a timestamp one.
