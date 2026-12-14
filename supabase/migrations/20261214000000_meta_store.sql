-- The meta store (rplat.adapters.meta): records, their references, the blob usage ledger, spent start tokens.
-- Applied to the schema on the connection's search_path. Safe to run twice. Keep in step with
-- rplat/adapters/meta/_sql.py, _ledger.py and _spent.py (tests/store/test_migrations.py checks the columns).

create table if not exists records (
    kind        varchar(40)  not null,
    id          varchar(40)  not null,
    created_at  timestamptz,
    workspace_id varchar(40),
    station_id  varchar(40),
    task_id     varchar(40),
    session_id  varchar(40),
    plan_id     varchar(40),
    site_id     varchar(40),
    body        text         not null,
    version     integer      not null default 1,
    chain       varchar(120),
    primary key (kind, id)
);
create index if not exists ix_records_created_at   on records (created_at);
create index if not exists ix_records_workspace_id on records (workspace_id);
create index if not exists ix_records_station_id   on records (station_id);
create index if not exists ix_records_task_id      on records (task_id);
create index if not exists ix_records_session_id   on records (session_id);
create index if not exists ix_records_plan_id      on records (plan_id);
create index if not exists ix_records_site_id      on records (site_id);
create index if not exists ix_kind_station         on records (kind, station_id);
-- one v1 per key and one record per version of a task or recipe (chain is null for every other kind)
create unique index if not exists uq_records_chain on records (kind, workspace_id, chain);

create table if not exists links (
    src_id       varchar(40)  not null,
    dst_id       varchar(40)  not null,
    src_kind     varchar(40)  not null,
    workspace_id varchar(40)  not null,
    path         varchar(200) not null,
    primary key (src_id, dst_id)
);
-- covers the impact query: dst_id first, then every column it returns
create index if not exists ix_links_dst          on links (dst_id, workspace_id, src_kind, src_id, path);
create index if not exists ix_links_workspace_id on links (workspace_id);

create table if not exists blob_ledger_stores (
    store varchar(1200) primary key,
    used  bigint not null,
    gen   bigint not null default 0
);
create table if not exists blob_ledger_objects (
    store    varchar(1200) not null,
    key      varchar(1024) not null,
    prefix   varchar(255)  not null,
    size     bigint,
    held     bigint  not null,
    inflight integer not null,
    gen      bigint  not null default 0,
    primary key (store, key)
);

create table if not exists spent_tokens (
    token_id      varchar(40) primary key,
    expires_at_ns bigint not null,
    spent_at_ns   bigint not null
);
create index if not exists ix_spent_tokens_expires_at_ns on spent_tokens (expires_at_ns);
