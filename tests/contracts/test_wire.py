import json

import jsonschema
import pytest

from point_cloud_skill.contracts import ACTION_SCHEMA, OBSERVATION_SCHEMA, ActionEnvelope, ErrorCode, WireError
from point_cloud_skill.contracts.wire import loads_strict

GOOD = {"protocol": "pch/1", "tool": "select.pick",
        "args": {"render_id": "r:3", "pixel": [318, 241], "radius_px": 3}, "memo": "seed on blue chair"}


def test_schemas_are_valid_draft_2020_12():
    jsonschema.Draft202012Validator.check_schema(ACTION_SCHEMA)
    jsonschema.Draft202012Validator.check_schema(OBSERVATION_SCHEMA)


def test_envelope_ok_from_text_and_dict():
    a = ActionEnvelope.from_json(json.dumps(GOOD))
    assert a.tool == "select.pick" and a.args["pixel"] == [318, 241] and a.memo == "seed on blue chair"
    assert ActionEnvelope.from_json(GOOD) == a
    assert json.loads(a.to_json()) == {k: v for k, v in GOOD.items() if k != "protocol"}
    assert a.protocol == "pch/1" and a.action_id is None and a.observation_id is None


def test_envelope_minimal_and_protocol_optional():
    """Only tool and args are required; protocol defaults to pch/1."""
    a = ActionEnvelope.from_dict({"tool": "edit.undo", "args": {}})
    assert (a.tool, a.args, a.memo, a.protocol) == ("edit.undo", {}, None, "pch/1")
    assert ActionEnvelope.from_dict({"protocol": "pch/1", "tool": "edit.undo", "args": {}}) == a


@pytest.mark.parametrize("field, value", [("action_id", "a:4"), ("observation_id", "o:3")])
def test_engine_assigned_fields_are_rejected(field, value):
    """action_id and observation_id belong to the engine; a client that sends them is told so."""
    with pytest.raises(WireError) as ei:
        ActionEnvelope.from_dict({**GOOD, field: value})
    assert ei.value.code == ErrorCode.INVALID_ENVELOPE
    assert field in ei.value.message and "pcs numbers actions itself" in ei.value.message


def test_memo_boundary():
    ActionEnvelope.from_dict({**GOOD, "memo": "x" * 200})
    with pytest.raises(WireError):
        ActionEnvelope.from_dict({**GOOD, "memo": "x" * 201})


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("tool"),
    lambda d: d.pop("args"),
    lambda d: d.update(protocol="pch/2"),
    lambda d: d.update(tool=""),
    lambda d: d.update(action_id="a:1"),
    lambda d: d.update(observation_id="o:0"),
    lambda d: d.update(args=[1, 2]),
    lambda d: d.update(memo=None),
    lambda d: d.update(reasoning="because"),
])
def test_envelope_rejects(mutate):
    d = json.loads(json.dumps(GOOD))
    mutate(d)
    with pytest.raises(WireError) as ei:
        ActionEnvelope.from_dict(d)
    assert ei.value.code == ErrorCode.INVALID_ENVELOPE
    assert ei.value.to_error_info().code == ErrorCode.INVALID_ENVELOPE


@pytest.mark.parametrize("text", [
    '{"a":1,"a":2}', '{"x": NaN}', '{"x": Infinity}', "{'a': 1}", '{"a":1,}', "", "```json\n{}\n```",
])
def test_strict_loads_rejects(text):
    with pytest.raises(WireError) as ei:
        loads_strict(text)
    assert ei.value.code == ErrorCode.INVALID_JSON


def test_args_not_validated_at_envelope_stage():
    # Unknown arg fields are the args stage's job (INVALID_ARGS against the ToolSpec), not the envelope's.
    ActionEnvelope.from_dict({**GOOD, "args": {"anything": True}})


# ---------------------------------------------------------------- handles and schema shapes

@pytest.mark.parametrize("s, ok", [
    ("o:0", True), ("sel:1", True), ("ps:2/c:1", True), ("r:10", True),
    ("sel:0", False), ("obj:0", False), ("prev:0", False), ("ps:0", False), ("r:0", False),
    ("ps:1/c:0", False), ("ps:0/c:1", False), ("o:01", False), ("c:1", False),
])
def test_handle_pattern_matches_parser(s, ok):
    """o:0 is the only zero-numbered handle; schema pattern and Handle.parse agree."""
    import re

    from point_cloud_skill.contracts import is_handle_string
    from point_cloud_skill.contracts.ids import HANDLE_PATTERN

    assert bool(re.search(HANDLE_PATTERN, s)) == ok == is_handle_string(s)


def test_args_format_checker_flags_handles():
    """Handle-typed args use format pch-handle; failures are distinguishable as format errors."""
    from point_cloud_skill.contracts import ARGS_FORMAT_CHECKER, HANDLE_ARG_SCHEMA

    schema = {"type": "object", "properties": {"h": HANDLE_ARG_SCHEMA}}
    v = jsonschema.Draft202012Validator(schema, format_checker=ARGS_FORMAT_CHECKER)
    assert not list(v.iter_errors({"h": "sel:3"}))
    errs = list(v.iter_errors({"h": "sel3"}))
    assert len(errs) == 1 and errs[0].validator == "format"
    assert [e.validator for e in v.iter_errors({"h": 3})] == ["type"]


def test_observation_schema_violation_is_invalid_envelope():
    """Schema violations are INVALID_ENVELOPE; INVALID_JSON is only for unparseable text."""
    from point_cloud_skill.contracts.wire import validate_observation_dict

    with pytest.raises(WireError) as ei:
        validate_observation_dict({"observation_id": "o:0"})
    assert ei.value.code == ErrorCode.INVALID_ENVELOPE


def test_cutaway_and_scene_card_shapes():
    """Cutaway and scene_card have closed shapes."""
    from point_cloud_skill.contracts import CutawaySpec, Handle

    def sub(name: str) -> jsonschema.Draft202012Validator:
        return jsonschema.Draft202012Validator({"$defs": OBSERVATION_SCHEMA["$defs"], "$ref": f"#/$defs/{name}"})

    cut = CutawaySpec("auto", [Handle("sel", 2)], "ceiling hidden")
    assert not list(sub("cutaway").iter_errors(cut.to_dict()))
    assert CutawaySpec.from_dict(cut.to_dict()) == cut
    with pytest.raises(ValueError):
        CutawaySpec("auto", ["sel:2"])  # type: ignore[list-item]
    card_v = sub("scene_card")
    card = {"scene_id": "s", "adapter": "a", "units": "m", "up": "+Z", "extent": {"min": [0, 0, 0], "max": [1, 1, 1]},
            "n_points": 1, "frames": [], "track": "T0", "edit": False, "tools_enabled": [],
            "image_policy": {"max_per_obs": 2, "size": [640, 478]}, "budget": {}}
    assert not list(card_v.iter_errors(card))
    assert list(card_v.iter_errors({**card, "units": "mm"}))
    assert list(card_v.iter_errors({k: v for k, v in card.items() if k != "n_points"}))
