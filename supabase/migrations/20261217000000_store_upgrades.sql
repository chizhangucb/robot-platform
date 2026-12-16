-- One-time upgrade steps that have run on this database (rplat/adapters/meta/_sql.py, CHI-999). An open that finds
-- a step's row does not run it again: the fence backfill used to read every event body on every open. Safe to run
-- twice.

create table if not exists store_upgrades (
    name    varchar(80) primary key,
    done_at timestamptz not null
);
-- No policies: only the service role (the platform itself) reads or writes it, as for every meta table.
alter table store_upgrades enable row level security;

-- 20261216000000_fences.sql ran the fence backfill in SQL: record it, so the adapter does not run it again.
insert into store_upgrades (name, done_at) values ('fences_backfill', now())
on conflict do nothing;
