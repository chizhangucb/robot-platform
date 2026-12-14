# 0015. Rights of imported and derived data

Status: accepted (B12)

## Context

ADR 0007 keeps rights and allowed exports out of the raw file: people decide or correct them after capture, and a sealed file never changes. B12 brings in data that other people recorded (LeRobot datasets) and data the platform recorded earlier (rollout and watch sessions copied into new datasets). Each needs a licence, and a missing or unclear one must never end up exportable.

## Decision

- **Raw keeps the claim, not the decision.** Every imported session carries one `source_import` event: where the data came from, the revision, the licence the source claimed (as stated, with the README and `info.json` values when they disagree), the hash of every source file, and each episode's own claimed rights. It is the immutable source record. Nothing in it is a decision.
- **The index decides.** `Episode.rights` starts from that claim when the index is built, and a person's label lays over it:
  - The most restrictive claim wins. Every licence named for a session must be clear. A missing licence, `other`, `unknown`, or several licences is unknown. Two different clear licences are a conflict, which is unknown too.
  - Unknown or conflicting rights carry `license_unknown` (and `license_conflict`). An episode with either has no allowed exports, whatever a label row says, and `allowed_export` labels are refused.
  - A person clears it with the `license` label: `Index.add_label(episode, "license", "<licence>", member_id=...)`. The value must be a clear licence and a member is required. The latest label wins, it removes `license_unknown` and `license_conflict`, and the label row records who and when. A decision survives a rebuild, because labels are kept. It still does not allow an export: that stays a separate `allowed_export` label.
- **Derived data carries rights, it never makes them.** Rollout and watch hand on the rights the index holds for the origin episode (licence, owner, restrictions), including a person's licence decision. Where one session combines episodes, the most restrictive claim wins. Data captured here has no licence to carry: it is marked `station_capture`, which is not an unknown licence, and stays free to label. No source stamps a licence of its own.
- **Imports are all or nothing.** The sink checks every episode before writing, stages sessions in a hidden folder inside the raw folder, and moves them in only when all are complete. Each session names its import and the session count, and `Index.rebuild` leaves out the sessions of an import that is missing some. A rebuild also gates import sessions, so a kill before the index was written still flags failing episodes.

## Consequences

- A re-import of a dataset with an unknown licence is not exportable until someone with a name says what the licence is.
- The `station_capture` marker is a claim the sink cannot check. Only the rollout and watch sources set it, from the index's own record of a session captured here.
- The frozen contracts do not change. Lineage (`policy_call_id`, `chunk_offset`) goes through the sink in the frame's observations rather than as new `SourceFrame` fields.
