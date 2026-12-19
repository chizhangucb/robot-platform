"""`/health` says which build the deployed app runs (C13: the deployed app shows the same build), with no login."""
import pytest
from fastapi.testclient import TestClient

from rplat.api import create_app
from rplat.api.routes.health import BUILD_VARS
from rplat.platform import Platform

SHA = "98fff89f1c732162b56192662d151d4f2875b4ff"


@pytest.fixture
def get(tmp_path, monkeypatch):
    from rplat.adapters.login.fake import FakeLogin

    for k in BUILD_VARS:
        monkeypatch.delenv(k, raising=False)
    client = TestClient(create_app(Platform.ephemeral(tmp_path / "home"), FakeLogin()))
    return lambda: client.get("/health")


def test_the_railway_commit_is_shown_without_login(get, monkeypatch):
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", SHA)
    r = get()
    assert r.status_code == 200 and r.json() == {"status": "ok", "build": SHA}


def test_a_build_the_deploy_states_wins(get, monkeypatch):
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("RPLAT_BUILD", "ABC1234")
    assert get().json()["build"] == "abc1234"


@pytest.mark.parametrize("value", ["", "   ", "main", "not a sha", "abc", "g" * 40, "a" * 41, "abc1234\nx",
                                   "postgres://user:secret@host/db"])
def test_anything_but_a_commit_id_is_unknown_never_shown(get, monkeypatch, value):
    monkeypatch.setenv("RPLAT_BUILD", value)
    assert get().json() == {"status": "ok", "build": "unknown"}


def test_no_build_stated_is_unknown(get):
    assert get().json() == {"status": "ok", "build": "unknown"}
