# 0016. Rights of imported and derived data

Status: accepted (B12)

## Context

ADR 0007 keeps rights and allowed exports out of the raw file: people decide or correct them after capture, and a sealed file never changes. B12 brings in data that other people recorded (LeRobot datasets) and data the platform recorded earlier (rollout and watch sessions copied into new datasets). Each needs a licence, and a missing or unclear one must never end up exportable.

## Decision

- **Raw keeps the claim, not the decision.** Every imported session carries one `source_import` event: where the data came from, the revision, the licence the source claimed (as stated, with the README and `info.json` values when they disagree), the hash of every source file, and each episode's own claimed rights. It is the immutable source record. Nothing in it is a decision.
- **The index decides.** `Episode.rights` starts from that claim when the index is built, and a person's label lays over it:
  - The most restrictive claim wins. Every licence named for a session must be clear. A missing licence, `other`, `unknown`, or several licences is unknown. Two different clear licences are a conflict, which is unknown too: that includes a README front matter that lists more than one licence, and a README and `info.json` that disagree (every value is kept in raw as stated). A front matter that cannot be read, or a claim with a part that is not a name (a number, a map), is unknown, never "not stated".
  - Unknown or conflicting rights carry `license_unknown` (and `license_conflict`). An episode with either has no allowed exports, whatever a label row says, and `allowed_export` labels are refused.
  - A person clears it with the `license` label: `Index.add_label(episode, "license", "<licence>", member_id=..., meta=...)`. The value must be a clear licence. `member_id` must resolve, through A13's member and role store (`meta`) read at one settled version of the workspace's membership, to a live person member of the episode's workspace whose person holds the Admin role (`RIGHTS_ROLES`). A rights decision is a call about the workspace's legal position, so it sits with the role that governs the workspace (ADR 0012), not with data work: an Engineer, an agent, a removed or unknown member, another workspace's member, no store and no workspace record are all refused. The latest label wins, it removes `license_unknown` and `license_conflict`, and the label row records who and when. A decision survives a rebuild, because labels are kept. It still does not allow an export: that stays a separate `allowed_export` label.
- **Derived data carries rights, it never makes them.** Rollout and watch hand on the rights the index holds for the origin episode (licence, owner, restrictions), including a person's licence decision. Where one session combines episodes, the most restrictive claim wins. Data captured here has no licence to carry: it is marked `station_capture`, which is not an unknown licence, and stays free to label. No source stamps a licence of its own.
- **Imports are all or nothing, at every instruction.** Crash safety is by design, not by signal handling (round 2):
  - The index is published as generations. `manifest.json` names the file of each table; a change writes new files under new names, fsyncs them, then switches the manifest with one rename. Readers see the old generation or the new one, never a mix. Episodes and their `invalid` labels are always in the same generation, on import and on rebuild.
  - An import holds an exclusive lock (`<raw>/.imports/<id>.lock`) from before its first file until it is done; the OS drops it when the process dies. It stages its sessions in a hidden folder, writes its journal (`<raw>/.imports/<id>.json`, `pending`, naming every file) and only then moves them into the raw folder.
  - The import is committed only by the index switch that publishes all its sessions with their invalid labels. Its journal then says `committed`, with each file's sha256; the journal only lags the switch, and an import whose sessions are published is committed whatever its journal says (the journal is rolled forward). A failure after the switch (marking the journal, removing old table files) never undoes the import or reports it as refused: the import returns with a named line, and the command says the import was committed. Removing old table files is best effort; a later write removes what is left.
  - `Index.rebuild` indexes an import only if it is committed and complete: every session its journal names is there with the bytes it committed. An import that is not committed is never indexed. Once its lock is free, the next import or rebuild sweeps it (raw files, staging folder, journal, lock), each with a named report line. A raw file a published row references is never removed.
  - `tests/data/test_import_crash_points.py` stops an import, and a rebuild, before every disk step, both as an interrupt (cleanup runs) and as a crash (nothing more runs), and checks the import is wholly in or wholly out, the next import sweeps the rest, and a rebuild from raw alone agrees.

## Consequences

- A re-import of a dataset with an unknown licence is not exportable until someone with a name says what the licence is.
- The `station_capture` marker is a claim the sink cannot check. Only the rollout and watch sources set it, from the index's own record of a session captured here.
- A hub download is removed when the command ends, refused or not: it is never reused (a re-run downloads again), and the hash of every file used is in the `source_import` event.
- A workspace with no member store record (the local workspace before anyone signed in) cannot clear an unknown licence: nobody there can decide rights.
- The frozen contracts do not change. Lineage (`policy_call_id`, `chunk_offset`) goes through the sink in the frame's observations rather than as new `SourceFrame` fields.
