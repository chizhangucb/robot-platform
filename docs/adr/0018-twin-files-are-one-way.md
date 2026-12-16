# Twin files move one way: no downgrade path for scene.yaml, gates.json or sysid.json

Status: accepted (T3: CHI-1000, CHI-997)

## Context

B09 (PR #30) changed two files in a twin's work directory, and T3 changes a third:

- `scene.yaml`: a list value may carry an `elements` key, one source per element, so a fitted rolling friction is `identified` while its measured neighbours stay `measured`. Code before B09 reads a value as exactly `value` and `source` and refuses the extra key.
- `gates.json`: each gate entry carries a `source` beside its `result` (`hand-written` or `sysid:<run id>`). Code before B09 refuses an entry with a key it does not know.
- `sysid.json`: from T3 the run id hashes the fit's own numbers too (fitted values, error bars, predictions, correlations, the optimizer's status, the starts), so a hand-edited file no longer matches its run id. A `sysid.json` written before T3 has a run id made the old way, and T3 code refuses it on load; a file written by T3 code is refused by older code the same way.

Review asked whether the platform needs a downgrade path (CHI-1000; CHI-993 asks the same for B12's index).

## Decision

- **One way, written down, no downgrade code.** A twin directory written by B09 or later is not read by earlier code, and a `sysid.json` written before T3 is not read by T3 code. Both refuse by name (an unknown key, a run id that does not match); neither guesses or reads part of a file.
- **What a revert strands.** Reverting the code below B09 leaves every calibrated twin unreadable: `rplat twin` commands refuse its `scene.yaml` and `gates.json` until `rplat twin build --force` replaces the scene, which drops its measured and identified values and makes every gate stale. Reverting below T3, or moving a pre-T3 `sysid.json` forward, strands the saved fit: the contact gate refuses its evidence ("no usable saved fit") until `rplat twin calibrate` runs again. In both cases the way back is: build, measure, calibrate, then run the gates again. Copy the twin directory before a revert to keep the old files.
- **T3 does not change `gates.json` again.** The evidence source now travels inside the gate result (`GateResult.source`, so a result checked against one fit cannot be recorded as another's), but the file keeps it beside the result, where B09 put it. A record with a second copy inside the result is refused.
- **The stand-in real station is fixed.** `rplat twin calibrate` fits against the stand-in station in `rplat.adapters.robot._sim6_trials`, which always runs at gravity -9.81 m/s^2 and a 0.5 ms step, whatever the twin's scene says. A twin with a wrong gravity measurement still passes: gravity moves a push about 0.4 mm, inside the residual. The twin's own step must be one the push trials run (0.1 to 0.5 ms); a fresh build has sim6's 2 ms, and calibrate says how to measure the step in.

## Consequences

- A rollback of B09 or T3 costs a recalibration of every twin, not lost evidence that looks valid: nothing is read wrongly, it is refused.
- A later format change to a twin file adds a line here, with what a revert strands.
