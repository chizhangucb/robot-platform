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
