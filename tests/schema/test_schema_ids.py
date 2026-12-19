"""Ids per ADR 0009: type prefix, underscore, 16 lowercase Crockford base32 characters."""

import re

import pytest
from pydantic import ValidationError

from rplat import schema
from rplat.schema import ALL_RECORDS, PREFIXES, Episode, Station, derived_id, event_id, is_id, new_id
from rplat.schema.examples import one_of_each

ID = re.compile(r"^[a-z]{2,4}_[0-9a-hjkmnp-tv-z]{16}$")


def test_new_id_has_prefix_and_16_crockford_chars():
    for prefix in PREFIXES.values():
        i = new_id(prefix)
        assert ID.match(i), i
        assert i.startswith(prefix + "_")
        assert not set(i.split("_", 1)[1]) & set("ilou")


def test_new_id_refuses_unknown_prefix():
    with pytest.raises(ValueError, match="unknown id prefix"):
        new_id("st")
    with pytest.raises(ValueError):
        new_id("XX")


def test_ids_do_not_repeat():
    ids = {new_id("ep") for _ in range(20_000)}
    assert len(ids) == 20_000


def test_prefix_table_is_2_to_4_lowercase_letters_never_reused():
    assert all(re.fullmatch(r"[a-z]{2,4}", p) for p in PREFIXES.values())
    assert len(set(PREFIXES.values())) == len(PREFIXES)


def test_prefix_table_has_adr_starting_prefixes_including_norm_stats():
    adr = {
        "workspace": "ws",
        "member": "mem",
        "site": "site",
        "station": "sta",
        "station_snapshot": "snap",
        "template": "tpl",
        "task": "task",
        "session": "ses",
        "episode": "ep",
        "dataset_revision": "ds",
        "checkpoint": "ck",
        "norm_stats": "ns",
        "training_job": "job",
        "policy_call": "pc",
        "trial_plan": "tp",
        "trial": "tr",
        "comparison": "cmp",
        "promotion": "pro",
        "round": "rnd",
        "rollout": "ro",
        "experiment": "exp",
        "event": "ev",
    }
    for kind, prefix in adr.items():
        assert PREFIXES[kind] == prefix


def test_every_record_type_has_exactly_one_prefix_from_the_table():
    kinds = [r.record_kind() for r in ALL_RECORDS]
    assert len(set(kinds)) == len(kinds)
    assert set(kinds) == set(PREFIXES)
    for r in ALL_RECORDS:
        assert r.PREFIX == PREFIXES[r.record_kind()]


def test_records_get_an_id_of_their_own_type():
    for rec in one_of_each():
        assert is_id(rec.id, type(rec).PREFIX), rec.id


def test_record_refuses_an_id_of_another_type_or_old_format():
    ws = new_id("ws")
    with pytest.raises(ValidationError):
        Station(id=new_id("ep"), workspace_id=ws, name="bench")
    with pytest.raises(ValidationError):
        Station(id="sta_0123456789ab", workspace_id=ws, name="bench")  # 12 hex, the scaffold format
    with pytest.raises(ValidationError):
        Station(id="sta_ABCDEFGHJKMNPQRS", workspace_id=ws, name="bench")
    with pytest.raises(ValidationError):
        Station(id="sta_iiiiiiiiiiiiiiii", workspace_id=ws, name="bench")


def test_reference_fields_check_the_referenced_type():
    ws = new_id("ws")
    with pytest.raises(ValidationError):
        Episode(workspace_id=ws, session_id=new_id("sta"), station_id=new_id("sta"), index=0)


def test_derived_id_is_stable_and_well_formed():
    a = derived_id("ev", "ses_0000000000000000", "/session/events", "7")
    assert a == derived_id("ev", "ses_0000000000000000", "/session/events", "7")
    assert a != derived_id("ev", "ses_0000000000000000", "/session/events", "8")
    assert ID.match(a)


def test_event_id_from_session_topic_and_sequence():
    s = new_id("ses")
    e = event_id(s, "/session/events", 3)
    assert e.startswith("ev_") and e == event_id(s, "/session/events", 3)
    assert e != event_id(s, "/session/commits", 3)
    # parts are separated, so ("ab", "c") and ("a", "bc") differ
    assert derived_id("ev", "ab", "c") != derived_id("ev", "a", "bc")


def test_is_id():
    assert is_id(new_id("ep"))
    assert is_id(new_id("ep"), "ep")
    assert not is_id(new_id("ep"), "ses")
    assert not is_id("ep_3f9k2m7q8x1d4c6")
    assert not is_id(None)


def test_schema_module_exports_id_helpers():
    assert schema.ID_ALPHABET == "0123456789abcdefghjkmnpqrstvwxyz"


def test_any_id_field_refuses_an_unknown_prefix():
    from rplat.schema import Derivation

    ws = new_id("ws")
    with pytest.raises(ValidationError):
        Derivation(workspace_id=ws, operation="trim", source_ids=["zz_" + "0" * 16], output_id=new_id("ds"))
    with pytest.raises(ValidationError):
        Derivation(workspace_id=ws, operation="trim", source_ids=[new_id("ds")], output_id="zz_" + "0" * 16)
    assert not is_id("zz_" + "0" * 16)


def test_ids_with_trailing_text_are_refused():
    ws = new_id("ws")
    for bad in (ws + "\n", ws + "x", " " + ws):
        assert not is_id(bad)
        with pytest.raises(ValidationError):
            Station(workspace_id=bad, name="bench")


def test_derived_id_parts_refuse_nul_and_bad_sequences():
    with pytest.raises(ValueError, match="NUL"):
        derived_id("ev", "a\x00b", "c")
    s = new_id("ses")
    with pytest.raises(ValueError):
        event_id(s, "/t", -1)
    with pytest.raises(ValueError):
        event_id(s, "/t", True)
    with pytest.raises(TypeError):
        event_id(s, "/t", 1.5)


def test_events_from_a_raw_file_carry_topic_and_sequence_and_the_derived_id():
    from rplat.schema import Event

    ws, s = new_id("ws"), new_id("ses")
    e = Event(workspace_id=ws, type="episode_start", session_id=s, topic="/session/events", sequence=4)
    assert e.id == event_id(s, "/session/events", 4)
    assert Event.model_validate_json(e.model_dump_json()) == e
    with pytest.raises(ValidationError, match="derived"):
        Event(workspace_id=ws, id=new_id("ev"), type="x", session_id=s, topic="/session/events", sequence=4)
    with pytest.raises(ValidationError, match="together"):
        Event(workspace_id=ws, type="x", session_id=s, topic="/session/events")
    with pytest.raises(ValidationError, match="session_id"):
        Event(workspace_id=ws, type="x", topic="/session/events", sequence=1)
    alert = Event(workspace_id=ws, type="health_failed")
    assert is_id(alert.id, "ev") and alert.topic is None
