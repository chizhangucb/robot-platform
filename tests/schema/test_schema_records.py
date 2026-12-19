"""Every record round trips, carries its workspace, and is refused without one."""

import json

import jsonschema
import pytest
from pydantic import ValidationError

from rplat.schema import ALL_RECORDS, FRAME_MODELS, Workspace, all_json_schemas, json_schema, new_id
from rplat.schema.examples import example_frame, one_of_each

EXAMPLES = one_of_each()
BY_KIND = {type(r).record_kind(): r for r in EXAMPLES}
FRAMES = [example_frame()]


def test_examples_cover_every_record_type():
    assert set(BY_KIND) == {r.record_kind() for r in ALL_RECORDS}


@pytest.mark.parametrize("kind", sorted(BY_KIND))
def test_round_trip_json(kind):
    rec = BY_KIND[kind]
    cls = type(rec)
    back = cls.model_validate_json(rec.model_dump_json())
    assert back == rec
    assert back.model_dump_json() == rec.model_dump_json()


@pytest.mark.parametrize("kind", sorted(BY_KIND))
def test_round_trip_python(kind):
    rec = BY_KIND[kind]
    assert type(rec).model_validate(rec.model_dump()) == rec


def test_frame_round_trips():
    f = example_frame()
    assert type(f).model_validate_json(f.model_dump_json()) == f


@pytest.mark.parametrize("rec", EXAMPLES + FRAMES, ids=lambda r: type(r).__name__)
def test_record_without_workspace_is_refused(rec):
    body = rec.model_dump(mode="json")
    body.pop("workspace_id")
    with pytest.raises(ValidationError, match="workspace_id"):
        type(rec).model_validate(body)


@pytest.mark.parametrize("bad", ["", None, "sta_0000000000000000", "ws_", "ws_0123456789ab"])
@pytest.mark.parametrize("rec", EXAMPLES + FRAMES, ids=lambda r: type(r).__name__)
def test_record_with_a_bad_workspace_is_refused(rec, bad):
    body = rec.model_dump(mode="json")
    body["workspace_id"] = bad
    with pytest.raises(ValidationError):
        type(rec).model_validate(body)


def test_workspace_belongs_to_itself():
    w = Workspace(name="mine", workspace_id=new_id("ws"))
    assert w.workspace_id == w.id
    with pytest.raises(ValidationError, match="its own id"):
        Workspace(id=new_id("ws"), workspace_id=new_id("ws"), name="x")


def test_unknown_fields_are_refused():
    rec = BY_KIND["station"]
    body = rec.model_dump(mode="json") | {"colour": "red"}
    with pytest.raises(ValidationError):
        type(rec).model_validate(body)


# ---- exported JSON schema ----


@pytest.mark.parametrize("rec", EXAMPLES + FRAMES, ids=lambda r: type(r).__name__)
def test_exported_json_schema_validates_every_record(rec):
    schema = json_schema(type(rec))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(json.loads(rec.model_dump_json()), schema)


@pytest.mark.parametrize("rec", EXAMPLES + FRAMES, ids=lambda r: type(r).__name__)
def test_exported_json_schema_refuses_a_record_without_workspace(rec):
    body = json.loads(rec.model_dump_json())
    body.pop("workspace_id")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(body, json_schema(type(rec)))


def test_all_json_schemas_names_every_record_and_frame_model():
    names = set(all_json_schemas())
    assert names == {r.record_kind() for r in ALL_RECORDS} | {m.record_kind() for m in FRAME_MODELS}


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_no_vocabulary_is_locked_into_the_exported_schema():
    for name, schema in all_json_schemas().items():
        for node in _walk(schema):
            assert "enum" not in node, name
            assert "const" not in node, name
