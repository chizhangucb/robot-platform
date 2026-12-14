-- Login (A13): agent keys for rplat.adapters.login.supabase, and no table reachable through Supabase's REST API.
-- Applied to the schema on the connection's search_path. Safe to run twice.

-- Agent keys. Only the sha256 of the secret is kept. Reached with the service role key only.
create table if not exists rplat_agent_keys (
    key_id        varchar(16)  primary key,
    subject       varchar(200) not null,
    secret_sha256 varchar(64)  not null,
    created_at    timestamptz  not null default now(),
    revoked_at    timestamptz
);

-- Supabase serves every table in the public schema through its REST API, to anyone with the anon key and to
-- every signed-in user. Row level security with no policy shuts that door: only the table owner (the meta store's
-- own connection) and the service role key get through. Workspace checks live in rplat, not in policies.
alter table rplat_agent_keys    enable row level security;
alter table records             enable row level security;
alter table links               enable row level security;
alter table blob_ledger_stores  enable row level security;
alter table blob_ledger_objects enable row level security;
alter table spent_tokens        enable row level security;
