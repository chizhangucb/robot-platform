# Storage cap runbook

Cloudflare cannot hard-cap R2 spend, so the platform does it.

## What it does

- Every blob store `Platform` holds sits behind a byte quota (`rplat.store.quota`), whichever adapter is chosen or supplied. A store wrapped elsewhere is wrapped again with the platform's cap and events. A rules test (`tests/rules/test_blob_construction.py`) fails if code outside `rplat.adapters`, `rplat.store`, `rplat.platform` builds a blob adapter.
- A write that would pass the cap is refused before any byte is uploaded (`QuotaExceeded`), logged on `rplat.quota`, and raises a `storage_write_refused` event.
- If usage cannot be read, writes are blocked (`QuotaUnavailable`). Reads and deletes still work.
- Usage is kept in the meta store (tables `blob_ledger_stores`, `blob_ledger_objects`, in the same database as the records), per blob store: adapter plus bucket plus prefix, or the root path. A local folder and an R2 bucket on one home each have their own total, keys and reconcile.
- A write takes the store's write lock, reserves before upload, and a key counts the larger of its stored size and any size in flight. Bytes are given back only after an upload succeeds. If an upload errors, the object is checked: landed counts, untouched is rolled back, unclear keeps the larger size until `rplat storage check`.
- Overwrites count the size difference. Deletes give the bytes back.
- Crossing 80 percent of the cap raises one `storage_quota_warning` event.

## Cap

- Default 8 GB (decimal, 8 000 000 000 bytes) for remote adapters (`s3`). The local folder store has no cap by default (it costs nothing) and takes one if `quota.cap_bytes` is set; a configured cap applies to whichever adapter is in use. Largest allowed cap: 2^63-1. R2 Standard storage is free up to 10 GB-month, 1M Class A and 10M Class B operations a month ([pricing](https://developers.cloudflare.com/r2/pricing/), checked 2026-12-14).
- Change it in `rplat.yaml`:
  ```yaml
  quota:
    cap_bytes: 5000000000
    warn_fraction: 0.8
  ```
  or with `RPLAT_QUOTA_BYTES`. There is no off switch.
- Keep the cap under the free tier: the cap counts only what the platform wrote or last reconciled, so leave headroom for drift.

## Commands

- `rplat storage status [--json]`: used, cap, percent, largest top-level prefixes.
- `rplat storage check [--dry-run] [--force] [--json]`: lists the real bucket and makes the recorded usage match. Safe while writers are active: a key with an upload in flight, or reserved or written after the listing began, is never lowered. Run it after anyone writes to the bucket outside the platform. A process that crashed mid-upload leaves its reservation counted (the safe side); once nothing is writing, `--force` lets the listing win and clears it.
- `rplat storage lifecycle [--apply]`: shows, or sets, rules that expire `tmp/` and `conformance-test/` after 1 day. Other rules on the bucket are kept. Needs an S3-compatible blob adapter and a key allowed to edit bucket lifecycle.

## Lifecycle rule on R2

The day-to-day R2 key is object-scoped and gets `AccessDenied` on bucket lifecycle (seen 2026-12-14). Set the rule once with a key that can edit the bucket:

- S3 API: run `rplat storage lifecycle --apply` with an R2 token that has Admin Read & Write, then `rplat storage lifecycle` to read it back.
- Or wrangler (after `wrangler login`): `wrangler r2 bucket lifecycle add <bucket> rplat-expire-tmp tmp/ --expire-days 1` and the same for `conformance-test/`; check with `wrangler r2 bucket lifecycle list <bucket>`.

## When writes are refused

1. `rplat storage status` to see what is big.
2. Delete what is not needed, then `rplat storage check`.
3. Only then raise the cap, and only under the free tier.

## Known limits

- Objects written around the layer count as zero until `rplat storage check`, so the layer can undercount until then. Overwriting such a key counts its full new size (it over-counts, never under-counts).
- The fake meta store keeps usage in memory (tests only).
