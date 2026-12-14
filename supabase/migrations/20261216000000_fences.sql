-- Fences (rplat.store.integrity, rplat/adapters/meta/_sql.py): every id and blob key (key:<key>) a retention fence
-- event names, and the session it deletes (owner). A record that depends on a fenced id, or a session that holds a
-- fenced key it does not own, is refused in its own write transaction. Safe to run twice.

create table if not exists fences (
    dst_id varchar(1100) not null,
    src_id varchar(40)   not null,
    owner  varchar(40),
    primary key (dst_id, src_id)
);
-- No policies: only the service role (the platform itself) reads or writes it, as for every meta table.
alter table fences enable row level security;

-- Upgrade: fence rows for the retention events stored before this table existed, so a session deleted or mid-delete
-- before the upgrade stays fenced. The ids a fence event names are its rows in links; its blob keys are data.keys.
-- The adapter does the same on open (SQLRecords._backfill_fences). Idempotent.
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
