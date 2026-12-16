-- One-time upgrade steps that have run on this database (rplat/adapters/meta/_sql.py, CHI-999). An open that finds
-- a step's row does not run it again: the fence backfill used to read every event body on every open. Safe to run
-- twice.

create table if not exists store_upgrades (
    name    varchar(80) primary key,
    done_at timestamptz not null
);
-- No policies: only the service role (the platform itself) reads or writes it, as for every meta table.
alter table store_upgrades enable row level security;

-- The mark 'fences_backfill' says every fence event stored so far has its fence rows. So it is written in the same
-- transaction as a scan that covers every event up to it (D1 round 2, G2): an rplat from before the fences table
-- may have stored a deletion between 20261216000000_fences.sql and this file, and a mark written without a scan
-- would leave it unfenced for good. The locks are the ones the adapter's backfill takes (records first, then
-- fences, the order every writer takes them in): no event lands or changes until this transaction commits. This
-- file runs as one transaction (the Supabase CLI applies each migration in one); LOCK TABLE outside a transaction
-- block is an error, so a run without one fails here, before anything is marked.
lock table records in share mode;
lock table fences in share row exclusive mode;

-- The same backfill as 20261216000000_fences.sql (and SQLRecords._backfill_fences), run again under the locks.
insert into fences (dst_id, src_id, owner)
select l.dst_id, r.id, r.session_id
from records r
join links l on l.src_id = r.id
where r.kind = 'event'
  and (r.body::jsonb ->> 'type') in ('raw_session_deleting', 'raw_session_deleted')
on conflict do nothing;

insert into fences (dst_id, src_id, owner)
select 'key:' || (k.value #>> '{}'), r.id, r.session_id
from records r
cross join lateral jsonb_array_elements(
    case when jsonb_typeof(r.body::jsonb -> 'data' -> 'keys') = 'array'
         then r.body::jsonb -> 'data' -> 'keys' else '[]'::jsonb end) as k(value)
where r.kind = 'event'
  and (r.body::jsonb ->> 'type') in ('raw_session_deleting', 'raw_session_deleted')
  and jsonb_typeof(k.value) = 'string'
  and (k.value #>> '{}') <> ''
on conflict do nothing;

insert into store_upgrades (name, done_at) values ('fences_backfill', now())
on conflict do nothing;
