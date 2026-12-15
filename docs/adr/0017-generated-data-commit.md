# Generated data is committed by the index switch, and a rebuild reads content, not names

Status: accepted (B10, round 3)

## Context

`rplat twin generate` writes one generated session, a `twin_generate` derivation and index rows. Rounds 1 to 3 of review found the same classes again and again: a stop (an error, a second Ctrl-C, SIGTERM from any thread) part way through cleanup left rows, files or the derivation behind; a rebuild dropped a sealed capture because its file name looked like a staging or recovered file; a reproduction started from a place the episode never ran; provenance named a scene that did not run. Each round fixed the case reported. This ADR closes the classes.

## Decision

- **One commit point.** Generated data is live only once the index switch that lists it (ADR 0016's manifest switch) is done. Before that switch nothing reads it; after it the set is whole and is never undone. An interrupt after the switch returns the committed set with a named line, as ADR 0016 does for imports.
- **A durable run journal, finished by the next open.** Each run holds a lock and a journal at `<index>/twin-generate-runs/<run>.{lock,json}` from before its first file. The journal names the draft, the final file, the session and the derivation, and says `staged` or `publishing` (with the time it said so). Cleanup is idempotent and resumable: it rolls forward when the index lists the session, rolls back when it can prove nothing was published (the run is staged, or the index was born after the run said publishing and does not list it), and otherwise moves the files to `<staging>/quarantine/<run>/`, never deletes them. The journal goes last. `Index()` and `Datasets.from_platform` (every command) finish every run whose lock is free before anything reads the index. Signals are held while cleanup runs on the main thread and raised again after it; cleanup that is stopped anyway is finished by the next open.
- **The file says it is generated.** A generated session carries a metadata record `rplat.twin_generate` (run id, session id). It extends ADR 0007's "what the file alone can rebuild": the index refuses a marker that names another session, and refuses to publish a session whose run has a journal unless that run publishes it.
- **Rebuild never decides by name.** A rebuild reads every `*.mcap` under the raw folder. A recovered copy is known by its `rplat.recovery` record: it is skipped only when the original it was recovered from (same session, same source bytes) is there; otherwise it is indexed and flagged `recovered`. A file whose run is still in flight is left out with a named reason; a file whose run stopped and is not finished stops the rebuild with a named error. Every other sealed, readable capture is kept, whatever it is called and wherever it sits.
- **A reproduction starts where the episode ran.** The start is the episode's recorded state (ball, tray, arm), or its seed drawn on exactly the scene (`scene:` tag) or asset pin (the session snapshot's `asset_pins`) it recorded. Anything else is refused by name. `reproduced` needs the start read back after the reset to equal the recorded one, checked in code.
- **Provenance is what executed.** The generator honours the scene (writes and reads back every value) and computes the digest from the scene that was loaded. A supplied digest that does not match is refused by name before any motion.

## Consequences

- A generate that is stopped can leave a journal and files until the next command opens the index. Nothing reads them in between: they are not listed, and a rebuild refuses to run past them.
- Tests stop cleanup at every line (a settrace sweep) with process-directed SIGINT and SIGTERM and a second thread alive, stop it with an exception at every line, and kill -9 the process at eight points; each ends with nothing live after the next open (`tests/twin/test_b10_round3.py`).
