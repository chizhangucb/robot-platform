-- Fences (rplat.store.integrity, rplat/adapters/meta/_sql.py): every id a retention fence event names. A record
-- that depends on a fenced id is refused in its own write transaction. Safe to run twice.

create table if not exists fences (
    dst_id varchar(40) not null,
    src_id varchar(40) not null,
    primary key (dst_id, src_id)
);
