-- Fences (rplat.store.integrity, rplat/adapters/meta/_sql.py): every id a retention fence event names. A record
-- that depends on a fenced id is refused in its own write transaction. Safe to run twice.

create table if not exists fences (
    dst_id varchar(40) not null,
    src_id varchar(40) not null,
    primary key (dst_id, src_id)
);
-- No policies: only the service role (the platform itself) reads or writes it, as for every meta table.
alter table fences enable row level security;
