"""Parser / validator / resolver: golden fixtures, text-stage edge cases, handle mapping, freshness, fuzz."""

from __future__ import annotations

import json
import random

import pytest
from rt_stub_specs import STUB_SPECS

from point_cloud_skill.contracts import ERROR_CODES, ErrorCode, Handle
from point_cloud_skill.runtime.errors import ProtocolError
from point_cloud_skill.runtime.protocol import (
    PreviewInfo,
    ProposalInfo,
    RenderInfo,
    ResolveContext,
    extract_object,
    parse_action,
    validate_action,
)
from point_cloud_skill.testing.golden import load_golden

CASES = [(c["name"], c["raw"], c["context"], c["expect"]) for c in load_golden("action")]
for _ep in load_golden("episode"):
    for _i, _s in enumerate(_ep["steps"]):
        CASES.append((f"{_ep['name']}[{_i}]", _s["action_raw"], _s["context"], _s["expect"]))


def test_stub_specs_cover_protocol_table():
    assert len(STUB_SPECS) == 25  # including view.ego and storage.*


@pytest.mark.parametrize("name, raw, context, expect", CASES, ids=[c[0] for c in CASES])
def test_golden_action(name, raw, context, expect):
    """Every golden action passes the parser/validator with its expected stage and error code."""
    ctx = ResolveContext.from_golden(context, STUB_SPECS)
    if expect["ok"]:
        va = validate_action(raw, ctx)
        assert va.envelope.to_dict() == expect["envelope"]
        assert va.spec.name == expect["envelope"]["tool"]
    else:
        with pytest.raises(ProtocolError) as ei:
            validate_action(raw, ctx)
        assert (ei.value.stage, ei.value.code.value) == (expect["stage"], expect["error_code"]), ei.value.message


def test_golden_covers_every_stage():
    stages = {c[3].get("stage") for c in CASES if not c[3]["ok"]}
    assert stages == {"text", "envelope", "args", "resolve"}


# ------------------------------------------------------------------------------------------------ text stage

GOOD = '{"protocol":"pch/1","tool":"view.preset","args":{"preset":"top"}}'


@pytest.mark.parametrize("raw", [
    GOOD, "  \n" + GOOD + "\n ", "```json\n" + GOOD + "\n```", "```\n" + GOOD + "\n```", "```JSON\n" + GOOD + "\n```",
    "﻿" + GOOD, "```json\r\n" + GOOD + "\r\n```",
])
def test_text_accepts_bare_or_one_fence(raw):
    assert parse_action(raw).tool == "view.preset"


@pytest.mark.parametrize("raw, code", [
    ("", "INVALID_JSON"),
    ("   ", "INVALID_JSON"),
    ("I think I should pick the chair", "INVALID_JSON"),
    ('{"protocol":"pch/1",', "INVALID_JSON"),
    ('{"a":1,"a":2}', "INVALID_JSON"),                      # duplicate keys are never silently merged
    ('{"x": NaN}', "INVALID_JSON"),
    ("```json\n" + GOOD, "INVALID_JSON"),                    # unterminated fence
    ("Sure!\n" + GOOD, "PROSE_OUTSIDE_JSON"),
    (GOOD + "\nDone.", "PROSE_OUTSIDE_JSON"),
    ("Here it is:\n```json\n" + GOOD + "\n```", "PROSE_OUTSIDE_JSON"),
    ("```json\n" + GOOD + "\n```\nthanks", "PROSE_OUTSIDE_JSON"),
    (GOOD + GOOD, "MULTIPLE_ACTIONS"),
    (GOOD + "\n" + GOOD, "MULTIPLE_ACTIONS"),
    ("first: " + GOOD + " second: " + GOOD, "MULTIPLE_ACTIONS"),
    ("```json\n" + GOOD + "\n```\n```json\n" + GOOD + "\n```", "MULTIPLE_ACTIONS"),
    ("```json\n" + GOOD + "\n" + GOOD + "\n```", "MULTIPLE_ACTIONS"),
])
def test_text_stage_errors(raw, code):
    with pytest.raises(ProtocolError) as ei:
        parse_action(raw)
    assert ei.value.stage == "text" and ei.value.code.value == code


def test_braces_inside_strings_are_not_objects():
    raw = GOOD[:-1] + ',"memo":"a {b} c } {"}'
    assert parse_action(raw).memo == "a {b} c } {"


@pytest.mark.parametrize("obj", [[1, 2], "x", 3, None, {"protocol": "pch/1"}])
def test_non_envelope_values_are_envelope_errors(obj):
    with pytest.raises(ProtocolError) as ei:
        parse_action(json.dumps(obj))
    assert ei.value.stage == "envelope" and ei.value.code == ErrorCode.INVALID_ENVELOPE


def test_dict_actions_must_be_pure_json():
    d = json.loads(GOOD)
    assert parse_action(d).tool == "view.preset" and parse_action(d).action_id is None
    d["args"] = {"preset": "top", "radius_m": float("nan")}
    with pytest.raises(ProtocolError) as ei:
        parse_action(d)
    assert ei.value.code == ErrorCode.INVALID_JSON
    with pytest.raises(ProtocolError):
        parse_action(12)  # not text, not a dict
    assert extract_object("[1]") == [1]


# ------------------------------------------------------------------------------------------------ args stage

def _ctx(**kw) -> ResolveContext:
    base = dict(track="T1", edit=False, scene_rev=2, latest_observation="o:5", specs=STUB_SPECS,
                renders={Handle("r", 3): RenderInfo(2, {1: Handle("ps", 1, "c", 1), 2: Handle("ps", 1, "c", 2)}),
                         Handle("r", 1): RenderInfo(1, {})},
                proposal_sets={Handle("ps", 1): ProposalInfo(2, frozenset({1, 2, 3}))},
                persistent=frozenset({Handle("sel", 1), Handle("obj", 2)}),
                previews={Handle("prev", 4): PreviewInfo(2, 4)})
    base.update(kw)
    return ResolveContext(**base)


def _act(tool: str, args: dict, obs: str = "o:5") -> dict:
    """An action dict; ``obs`` (the observation it answers) is documentation only: never sent."""
    return {"tool": tool, "args": args}


def _fail(action, ctx=None) -> tuple[str, str]:
    with pytest.raises(ProtocolError) as ei:
        validate_action(action, ctx or _ctx())
    assert ei.value.code.value in ERROR_CODES
    return ei.value.stage, ei.value.code.value


@pytest.mark.parametrize("tool, args, expect", [
    ("select.pick", {"render_id": "r3", "pixel": [1, 2]}, ("resolve", "UNKNOWN_HANDLE")),
    ("select.pick", {"render_id": "sel:0", "pixel": [1, 2]}, ("resolve", "UNKNOWN_HANDLE")),
    ("select.pick", {"render_id": 3, "pixel": [1, 2]}, ("args", "INVALID_ARGS")),
    ("select.pick", {"render_id": "r3", "pixel": [1]}, ("args", "INVALID_ARGS")),  # args violations win
    ("view.preset", {"preset": "top", "focus": "sel 1"}, ("resolve", "UNKNOWN_HANDLE")),  # oneOf branch format
    ("view.preset", {"preset": "top", "focus": 5}, ("args", "INVALID_ARGS")),
    ("select.show", {"handles": ["sel:1", "obj2"]}, ("resolve", "UNKNOWN_HANDLE")),
    ("measure.distance", {"a": "sel:1", "b": "obj:2"}, ("args", "INVALID_ARGS")),  # missing definition
])
def test_args_stage_and_handle_format(tool, args, expect):
    assert _fail(_act(tool, args)) == expect


def test_non_handle_strings_are_not_resolved():
    va = validate_action(_act("select.save", {"source": "prev:4", "name": "sel:99"}), _ctx())
    assert va.handles == (Handle("prev", 4),)


def test_malformed_handle_ranks_after_track():
    assert _fail(_act("select.pick", {"render_id": "r3", "pixel": [1, 2]})) == ("resolve", "UNKNOWN_HANDLE")
    assert _fail(_act("edit.delete", {"handle": "sel1"})) == ("resolve", "TOOL_NOT_IN_TRACK")


# ------------------------------------------------------------------------------------------------ resolve stage

@pytest.mark.parametrize("tool, args, expect", [
    ("select.lasso", {}, "UNKNOWN_TOOL"),
    ("edit.delete", {"handle": "sel:1"}, "TOOL_NOT_IN_TRACK"),
    ("select.pick", {"render_id": "r:1", "pixel": [1, 2]}, "STALE_RENDER"),
    ("select.pick", {"render_id": "r:2", "pixel": [1, 2]}, "UNKNOWN_HANDLE"),
    ("select.pick", {"render_id": "sel:1", "pixel": [1, 2]}, "UNKNOWN_HANDLE"),  # wrong kind for render_id
    ("candidate.inspect", {"render_id": "r:3", "marks": [1, 7]}, "UNKNOWN_HANDLE"),  # mark not shown in r:3
    ("candidate.inspect", {"handles": ["ps:1/c:9"]}, "UNKNOWN_HANDLE"),
    ("candidate.inspect", {"handles": ["ps:2/c:1"]}, "UNKNOWN_HANDLE"),
    ("measure.box", {"handle": "sel:7"}, "UNKNOWN_HANDLE"),
    ("measure.box", {"handle": "prev:9"}, "UNKNOWN_HANDLE"),
])
def test_resolve_errors(tool, args, expect):
    assert _fail(_act(tool, args)) == ("resolve", expect)


def test_freshness_is_by_scene_rev():
    # proposal set made at rev 2 is fresh at rev 2, stale at rev 3, also through marks
    ok = validate_action(_act("candidate.inspect", {"render_id": "r:3", "marks": [2]}), _ctx())
    assert Handle("ps", 1, "c", 2) in ok.handles
    stale = _ctx(scene_rev=3, renders={Handle("r", 3): RenderInfo(3, {1: Handle("ps", 1, "c", 1)})})
    assert _fail(_act("candidate.inspect", {"render_id": "r:3", "marks": [1]}), stale) == ("resolve", "STALE_PROPOSAL")
    assert _fail(_act("select.save", {"source": "ps:1/c:1", "name": "x"}), stale) == ("resolve", "STALE_PROPOSAL")
    assert _fail(_act("select.save", {"source": "prev:4", "name": "x"}), stale) == ("resolve", "STALE_STATE")


def test_preview_expires_three_observations_after_creation():
    # made while o:4 was the latest -> announced in o:5, usable while o:5..o:7 is the latest
    for n in (5, 6, 7):
        validate_action(_act("select.save", {"source": "prev:4", "name": "x"}, obs=f"o:{n}"),
                        _ctx(latest_observation=f"o:{n}"))
    late = _act("select.save", {"source": "prev:4", "name": "x"}, obs="o:8")
    assert _fail(late, _ctx(latest_observation="o:8")) == ("resolve", "UNKNOWN_HANDLE")
    # golden fixtures carry no creation observation: no TTL
    ctx = ResolveContext.from_golden({"track": "T1", "edit": False, "scene_rev": 2, "latest_observation": "o:99",
                                      "previews": {"prev:4": {"scene_rev": 2}}}, STUB_SPECS)
    validate_action(_act("select.save", {"source": "prev:4", "name": "x"}, obs="o:99"), ctx)


def test_engine_assigned_fields_are_envelope_errors():
    """A client never names an action or an observation: both fields are INVALID_ENVELOPE (no staleness check)."""
    for extra in ({"action_id": "a:9"}, {"observation_id": "o:2"}):
        assert _fail({**_act("measure.box", {"handle": "sel:1"}), **extra}) == ("envelope", "INVALID_ENVELOPE")
    va = validate_action(_act("measure.box", {"handle": "sel:1"}), _ctx())
    assert va.notes == () and va.envelope.protocol == "pch/1"


def test_track_and_edit_gating():
    t0 = _ctx(track="T0")
    assert _fail(_act("candidate.propose", {"scale": "fine"}), t0) == ("resolve", "TOOL_NOT_IN_TRACK")
    validate_action(_act("edit.delete", {"handle": "sel:1"}), _ctx(edit=True))
    validate_action(_act("edit.delete", {"handle": "sel:1"}), _ctx(track="T0", edit=True))
    validate_action(_act("answer.final", {"answer": "a", "grounding": [], "confidence": 0.1,
                                          "limitations": "none"}), t0)


# ------------------------------------------------------------------------------------------------ fuzz

_ALPHABET = list('{}[]":,`\n abcdefghijklmnopqrstuvwxyz0123456789-_./') + ["```json\n", "\n```", GOOD]


def _mutate(rng: random.Random, s: str) -> str:
    s = list(s)
    for _ in range(rng.randint(1, 4)):
        op = rng.random()
        i = rng.randrange(len(s) + 1)
        if op < 0.35 and s:
            del s[min(i, len(s) - 1)]
        elif op < 0.7:
            s.insert(i, rng.choice(_ALPHABET))
        elif s:
            s[min(i, len(s) - 1)] = rng.choice(_ALPHABET)
    return "".join(s)


def test_fuzz_parser_only_raises_protocol_errors():
    rng = random.Random(1234)
    seeds = [GOOD] + [c[1] for c in CASES]
    ctx = _ctx()
    codes = set()
    for _ in range(1000):
        raw = _mutate(rng, rng.choice(seeds))
        try:
            validate_action(raw, ctx)
        except ProtocolError as e:
            codes.add(e.code.value)
            assert e.code.value in ERROR_CODES and e.stage in ("text", "envelope", "args", "resolve")
    assert {"INVALID_JSON", "INVALID_ENVELOPE"} <= codes


def test_invalid_args_message_quotes_the_tools_arguments():
    with pytest.raises(ProtocolError) as ei:
        validate_action(_act("select.pick", {"render_id": "r:3"}), _ctx())
    assert ei.value.code == ErrorCode.INVALID_ARGS
    assert ei.value.message.endswith("; arguments: select.pick {render_id, pixel, radius_px?}"), ei.value.message


_FINAL = {"answer": "x", "confidence": 1, "limitations": ""}


@pytest.mark.parametrize("tool,args,expected", [
    ("view.ego", {"pitch_deg": -30}, "args: unknown argument 'pitch_deg' (did you mean 'd_pitch_deg'?)"),
    ("view.orbit", {"yaw": 30}, "unknown argument 'yaw' (did you mean 'd_yaw_deg'?)"),
    ("view.orbit", {"dYawDeg": 30}, "unknown argument 'dYawDeg' (did you mean 'd_yaw_deg'?)"),
    ("measure.height", {"handel": "sel:1"}, "unknown argument 'handel' (did you mean 'handle'?); missing 'handle'"),
    ("measure.height", {"object": "sel:1"}, "unknown argument 'object'; missing 'handle'"),
    ("candidate.propose", {"scale": "Mask3D"}, "(did you mean 'mask3d'?)"),
    ("answer.final", {**_FINAL, "grounding": [{"handle": "sel:1", "role": "targets"}]},
     "grounding/0/role: 'targets' is not one of ['target', 'reference', 'other'] (did you mean 'target'?)"),
    ("answer.final", {**_FINAL, "grounding": [{"handles": "sel:1", "role": "target"}]},
     "grounding/0: unknown argument 'handles' (did you mean 'handle'?)"),
])
def test_invalid_args_suggest_the_closest_valid_name(tool, args, expected):
    from point_cloud_skill.runtime.protocol import args_usage, validate_args
    from point_cloud_skill.tools.specs import TOOL_SPECS

    with pytest.raises(ProtocolError) as ei:
        validate_args(TOOL_SPECS[tool], args)
    assert ei.value.code == ErrorCode.INVALID_ARGS
    assert expected in ei.value.message
    assert ei.value.message.endswith("; arguments: " + args_usage(TOOL_SPECS[tool]))


def test_no_suggestion_for_an_unrelated_or_already_given_name():
    from point_cloud_skill.runtime.protocol import closest_name, validate_args
    from point_cloud_skill.tools.specs import TOOL_SPECS

    assert closest_name("anchor", ["target", "reference", "other"]) is None
    assert closest_name("", ["a"]) is None and closest_name("__", ["a"]) is None
    with pytest.raises(ProtocolError) as ei:
        validate_args(TOOL_SPECS["view.ego"], {"d_pitch_deg": 1, "d_pitch": 2, "q" * 5000: 1})
    assert "did you mean 'd_pitch_deg'" not in ei.value.message and len(ei.value.message) < 400
