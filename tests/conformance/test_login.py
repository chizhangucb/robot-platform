"""Login conformance: anything not provably valid is refused; links work once; revoked tokens stop."""

import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import AuthError, Identity, Unsupported

pytestmark = slot_targets("login")


@pytest.mark.parametrize("bad", ["", "garbage", "x" * 500, None])
def test_bad_tokens_are_refused(adapter, bad):
    with pytest.raises(AuthError):
        adapter.verify(bad)


def _inbox(adapter):
    """A declared email_link runs its section or fails: an adapter must hand its test a way to read the mail."""
    inbox = getattr(adapter, "inbox", None)
    if not callable(inbox):
        pytest.fail(
            f"login:{adapter.ADAPTER_NAME} declares email_link but its for_conformance instance has no "
            "inbox(email) -> code, so the link cannot be tested"
        )
    return inbox


def test_email_link_works_once(adapter):
    needs(adapter, "email_link")
    inbox = _inbox(adapter)
    ch = adapter.start_email_link("conformance@example.com")
    code = inbox("conformance@example.com")
    s = adapter.complete_email_link(ch, code)
    ident = adapter.verify(s.token)
    assert isinstance(ident, Identity) and ident.kind == "person" and ident.email == "conformance@example.com"
    with pytest.raises(AuthError):
        adapter.complete_email_link(ch, code)  # used
    adapter.revoke(s.token)
    with pytest.raises(AuthError):
        adapter.verify(s.token)


def test_wrong_code_is_refused_and_burns_the_link(adapter):
    needs(adapter, "email_link")
    inbox = _inbox(adapter)
    ch = adapter.start_email_link("conformance@example.com")
    code = inbox("conformance@example.com")
    with pytest.raises(AuthError):
        adapter.complete_email_link(ch, code + "x")
    with pytest.raises(AuthError):
        adapter.complete_email_link(ch, code)


def test_agent_keys(adapter):
    needs(adapter, "agent_keys")
    key = adapter.issue_agent_key("agent:conformance")
    ident = adapter.verify(key)
    assert ident.kind == "agent" and ident.subject == "agent:conformance"
    adapter.revoke(key)
    with pytest.raises(AuthError):
        adapter.verify(key)


@pytest.mark.parametrize(
    "cap,call",
    [
        ("email_link", lambda a: a.start_email_link("x@example.com")),
        ("agent_keys", lambda a: a.issue_agent_key("agent:x")),
    ],
)
def test_undeclared_capabilities_are_refused(adapter, cap, call):
    lacks(adapter, cap)
    with pytest.raises(Unsupported):
        call(adapter)
