"""PR 25 round 2 review probes (Codex), each kept as a test: the person, not the member record, is the unit.

A login may be several members of one workspace (a race, or two of its addresses). It holds all their roles, every
change of access acts on all of them, and a removal always wins a race with a claim.
"""
from fastapi.testclient import TestClient

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.supabase import SupabaseLogin
from rplat.api import app as appmod
from rplat.platform import Platform


# ---- P5: a login revoked since the route's cached check gets 401 from the write, not 500 ----

def test_revoked_cached_admin_gets_401_from_http_write(tmp_path):
    stub = SupabaseStub()

    def sb():
        return SupabaseLogin("https://stub", stub.anon_key, stub.service_key, transport=stub.transport(),
                             send_mail=False)

    cli, server = sb(), sb()
    c0 = cli.start_email_link("owner@example.com")
    token = cli.complete_email_link(c0, cli.inbox("owner@example.com")).token
    app = appmod.create_app(Platform.ephemeral(tmp_path), server)
    c = TestClient(app, raise_server_exceptions=False)
    h = {"Authorization": f"Bearer {token}"}
    ws = c.get("/me", headers=h).json()["workspaces"][0]["workspace_id"]
    cli.revoke(token)
    r = c.post(f"/workspaces/{ws}/members", headers=h, json={"email": "new@example.com", "roles": ["operator"]})
    assert r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer"
    for method, path, body in [("post", f"/workspaces/{ws}/agents", {"display_name": "b", "roles": ["operator"]}),
                               ("delete", f"/workspaces/{ws}/members/mem_0000000000000000", None)]:
        assert c.request(method, path, headers=h, json=body).status_code == 401
