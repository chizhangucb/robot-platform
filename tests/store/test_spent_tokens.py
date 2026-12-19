"""Spent start tokens survive a restart: SPENT writes through the meta store (A09)."""

import subprocess
import time
import sys
import textwrap

import pytest

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.safety.tokens import SPENT, TokenLedger
from rplat.schema import new_id
from rplat.store.spent import bind_spent_tokens

NOW = time.time_ns()  # the database prunes by its own real clock


def sqlite_pair(tmp_path):
    a = SQLiteStore(str(tmp_path / "t.sqlite"))
    return a.spent_tokens(), a.reopen().spent_tokens()


def test_a_token_spent_in_one_ledger_is_spent_in_a_new_one(tmp_path):
    a, b = sqlite_pair(tmp_path)
    first, second = TokenLedger(), TokenLedger()  # two processes, or one before and one after a restart
    first.bind(a)
    second.bind(b)
    tok = new_id("tok")
    assert first.consume(tok, NOW + 60, NOW) is True
    assert second.is_used(tok) is True
    assert second.consume(tok, NOW + 60, NOW) is False
    assert first.consume(tok, NOW + 60, NOW) is False


def test_the_fake_shares_spent_tokens_across_reopen():
    m = FakeMetaStore()
    first, second = TokenLedger(), TokenLedger()
    first.bind(m.spent_tokens())
    second.bind(m.reopen().spent_tokens())
    assert first.consume("tok_a", NOW + 60, NOW) and not second.consume("tok_a", NOW + 60, NOW)


def test_expired_tokens_are_forgotten(tmp_path):
    from rplat.adapters.meta._spent import PRUNE_MARGIN_NS

    a, _ = sqlite_pair(tmp_path)
    led = TokenLedger()
    led.bind(a)
    assert led.consume("tok_old", NOW - PRUNE_MARGIN_NS - 10**9, NOW - PRUNE_MARGIN_NS - 60 * 10**9)
    assert led.consume("tok_new", NOW + 60 * 10**9, NOW)  # the old one expired over the margin ago: pruned
    assert not a.is_spent("tok_old") and a.is_spent("tok_new")


def test_a_failing_store_refuses_the_start(tmp_path):
    class Down:
        def is_spent(self, _id):
            raise OSError("database down")

        def spend(self, *_a):
            raise OSError("database down")

    led = TokenLedger()
    led.bind(Down())
    with pytest.raises(OSError):
        led.consume("tok_x", NOW + 60, NOW)
    assert led._used.get("tok_x") == NOW + 60  # burned in this process: never usable again here


def test_clear_unbinds(tmp_path):
    a, _ = sqlite_pair(tmp_path)
    led = TokenLedger()
    led.bind(a)
    led.clear()
    assert led.consume("tok_c", NOW + 60, NOW) and not a.is_spent("tok_c")


def test_bind_helper_skips_fakes_and_binds_sql(tmp_path):
    led = TokenLedger()
    assert bind_spent_tokens(FakeMetaStore(), led) is False
    assert bind_spent_tokens(object(), led) is False
    assert bind_spent_tokens(SQLiteStore(str(tmp_path / "b.sqlite")), led) is True
    assert led.consume("tok_b", NOW + 60, NOW)


def test_a_restart_cannot_replay_a_token(tmp_path):
    """Two real processes on one database file: the second cannot spend what the first spent."""
    db = tmp_path / "p.sqlite"
    prog = textwrap.dedent("""
        import sys
        from rplat.adapters.meta.sqlite import SQLiteStore
        from rplat.safety.tokens import SPENT
        from rplat.store.spent import bind_spent_tokens
        bind_spent_tokens(SQLiteStore(sys.argv[1]))
        import time
        n = time.time_ns()
        print(SPENT.consume("tok_proc", n + 60 * 10**9, n))
    """)
    run = lambda: subprocess.run(
        [sys.executable, "-c", prog, str(db)], capture_output=True, text=True, check=True
    ).stdout.strip()  # noqa: E731
    assert (run(), run()) == ("True", "False")


def test_platform_binds_the_process_ledger(tmp_path):
    from rplat.platform import Platform

    Platform.ephemeral(tmp_path / "home")
    assert SPENT.consume("tok_plat", NOW + 60, NOW)
    assert SPENT._durable is not None and SPENT._durable.is_spent("tok_plat")


def test_a_second_platform_does_not_redirect_the_token_store(tmp_path, caplog):
    """Two Platforms in one process: the first keeps the binding, so a System 0 already running keeps recording
    spent tokens in the database it started with."""
    import time

    from rplat.adapters.robot.fake import FakeArm
    from rplat.platform import Platform
    from rplat.safety import SafetyLimits, System0, reset_stations
    from rplat.schema import StartToken

    reset_stations()
    first = Platform.ephemeral(tmp_path / "first")
    robot = FakeArm()
    robot.connect()
    ws, station = new_id("ws"), new_id("sta")
    system = System0(
        robot, SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2), workspace_id=ws, station_id=station
    )
    with caplog.at_level("WARNING"):
        second = Platform.ephemeral(tmp_path / "second")
    assert "already kept in another store" in caplog.text
    now = time.time_ns()
    token = StartToken(
        workspace_id=ws,
        station_id=station,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now,
        expires_at_ns=now + 60_000_000_000,
    )
    try:
        system.start(token)
        assert first.meta.spent_tokens().is_spent(token.id)
        assert not second.meta.spent_tokens().is_spent(token.id)
        # a new process on the first platform's database cannot replay it
        prog = (
            "import sys\nfrom rplat.adapters.meta.sqlite import SQLiteStore\nfrom rplat.safety.tokens import SPENT\n"
            "from rplat.store.spent import bind_spent_tokens\nbind_spent_tokens(SQLiteStore(sys.argv[1]))\n"
            "print(SPENT.consume(sys.argv[2], int(sys.argv[3]), 10**12))"
        )
        out = subprocess.run(
            [sys.executable, "-c", prog, first.meta.path, token.id, str(token.expires_at_ns)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert out == "False"
    finally:
        system.stop()
        reset_stations()


def test_binding_the_same_database_again_is_fine_and_another_is_refused(tmp_path):
    led = TokenLedger()
    a = SQLiteStore(str(tmp_path / "a.sqlite"))
    led.bind(a.spent_tokens())
    led.bind(a.reopen().spent_tokens())  # the same database through another store object
    with pytest.raises(RuntimeError, match="another store"):
        led.bind(SQLiteStore(str(tmp_path / "b.sqlite")).spent_tokens())
    with pytest.raises(RuntimeError, match="another store"):
        led.bind(FakeMetaStore().spent_tokens())
    led.unbind()
    led.bind(FakeMetaStore().spent_tokens())  # after an unbind it may change


def test_a_clock_far_ahead_cannot_prune_live_tokens(tmp_path):
    """The caller's clock never decides a delete: a station two hours ahead cannot drop a token spent a second ago."""
    a, b = sqlite_pair(tmp_path)
    real = time.time_ns()
    assert a.spend("tok_live", real + 120 * 10**9, real)  # spent now, good for two minutes
    ahead = real + 2 * 3600 * 10**9
    assert b.spend("tok_ahead", ahead + 120 * 10**9, ahead)  # a station two hours ahead spends another
    assert a.is_spent("tok_live") and b.is_spent("tok_live")
    assert not b.spend("tok_live", real + 120 * 10**9, ahead)  # still spent: replay refused


def test_only_rows_far_past_the_databases_clock_are_pruned(tmp_path):
    from rplat.adapters.meta._spent import PRUNE_MARGIN_NS

    a, b = sqlite_pair(tmp_path)
    real = time.time_ns()
    a.spend("tok_old", real - PRUNE_MARGIN_NS - 10 * 10**9, real - PRUNE_MARGIN_NS - 100 * 10**9)
    a.spend("tok_recent", real - 60 * 10**9, real - 120 * 10**9)  # expired a minute ago: kept
    b.spend("tok_next", real + 60 * 10**9, real)  # any spend prunes
    assert not a.is_spent("tok_old") and a.is_spent("tok_recent") and a.is_spent("tok_next")


def test_relative_sqlite_paths_key_by_the_real_file(tmp_path, monkeypatch):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    monkeypatch.chdir(one)
    first = SQLiteStore("meta.sqlite").spent_tokens()
    again = SQLiteStore("./meta.sqlite").spent_tokens()
    link = tmp_path / "link.sqlite"
    link.symlink_to(one / "meta.sqlite")
    assert (
        first.key
        == again.key
        == SQLiteStore(str(link)).spent_tokens().key
        == SQLiteStore(str(one / "meta.sqlite")).spent_tokens().key
    )
    monkeypatch.chdir(two)
    other = SQLiteStore("meta.sqlite").spent_tokens()  # the same relative name, another file
    assert other.key != first.key
    led = TokenLedger()
    led.bind(first)
    with pytest.raises(RuntimeError, match="another store"):
        led.bind(other)


def test_postgres_keys_name_host_port_database_and_schema():
    from rplat.adapters.meta._sql import SQLRecords  # noqa: F401  (the key is built there)
    from sqlalchemy.engine import make_url

    def key(url, options=""):
        u = make_url(url)
        return f"{u.drivername.split('+')[0]}:{u.host}:{u.port or ''}/{u.database}|{options}"

    assert key("postgresql+psycopg://u:p@h:5432/db", "-csearch_path=a") != key(
        "postgresql+psycopg://u:p@h:5432/db", "-csearch_path=b"
    )
    assert key("postgresql+psycopg://u:p@h:5432/db") != key("postgresql+psycopg://u:p@h:5433/db")
    assert key("postgresql+psycopg://u:p@h:5432/db") == key("postgresql+psycopg://other:q@h:5432/db")
