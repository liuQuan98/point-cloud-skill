"""Self-consistency of the golden pch/1 fixtures in point_cloud_skill/testing/golden_cases/.

The real text parser and resolver live in :mod:`point_cloud_skill.runtime`. Here we check that every fixture is well-formed,
that the envelope-stage expectations hold against ``ActionEnvelope``, that the protocol's section H actions are
verbatim, and that a deliberately tiny reference resolver (test-only) agrees with every resolve-stage expectation. The
protocol data (section F tool table, section H examples) comes from :mod:`point_cloud_skill.tools.protocol_table`.
"""

import re
from pathlib import Path

import jsonschema
import pytest

from point_cloud_skill.contracts import ActionEnvelope, ErrorCode, Handle, HandleError, Observation, WireError
from point_cloud_skill.contracts.wire import loads_strict
from point_cloud_skill.runtime.protocol import envelope_from_value
from point_cloud_skill.testing.fakes import FAKE_TOOL_SPECS
from point_cloud_skill.testing.golden import GOLDEN_DIR, KINDS, STAGES, golden_actions_jsonl, load_golden
from point_cloud_skill.tools.protocol_table import PROTOCOL_TOOLS, SECTION_H_EXAMPLES
from point_cloud_skill.tools.specs import TOOL_SPECS

ALL = load_golden()
ACTION_CASES = [(c["name"], c["raw"], c["context"], c["expect"]) for c in load_golden("action")]
for ep in load_golden("episode"):
    for i, s in enumerate(ep["steps"]):
        ACTION_CASES.append((f"{ep['name']}[{i}]", s["action_raw"], s["context"], s["expect"]))


#: tool name -> track column of the protocol's section F table.
TOOLS = {t.name: t.track for t in PROTOCOL_TOOLS}


def _single_object_text(raw: str) -> str:
    """Strip one enclosing ```json fence (the only text-stage leniency) for the envelope checks below."""
    s = raw.strip()
    if s.startswith("```json\n") and s.endswith("\n```") and s.count("```") == 2:
        return s[len("```json\n"):-len("\n```")]
    return s


def _envelope(text: str) -> ActionEnvelope:
    """The envelope stage as the parser runs it: ``ActionEnvelope.from_dict`` after the over-long memo truncation
    (:func:`point_cloud_skill.runtime.protocol.envelope_from_value`)."""
    return envelope_from_value(loads_strict(text))


def test_fixture_files_well_formed():
    assert len(ALL) >= 20
    for c in ALL:
        assert c["name"] == Path(c["_path"]).stem
        assert c["kind"] in KINDS and c["description"] and c["source"]
        expects = [c["expect"]] if c["kind"] != "episode" else [s["expect"] for s in c["steps"]]
        for e in expects:
            if not e["ok"]:
                ErrorCode(e["error_code"])
                if c["kind"] != "observation":
                    assert e["stage"] in STAGES


def test_required_cases_present():
    assert len(TOOLS) == 25 and TOOLS["answer.final"] == "all"  # the section F table parsed
    names = {c["name"] for c in ALL}
    for required in ["action_valid_pick", "episode_protocol_h_example1", "episode_protocol_h_example2",
                     "action_invalid_multiple_objects", "action_invalid_prose_before", "action_invalid_unknown_tool",
                     "action_invalid_malformed_handle", "action_invalid_stale_render"]:
        assert required in names
    codes = {c["expect"].get("error_code") for c in load_golden("action")}
    assert {"MULTIPLE_ACTIONS", "PROSE_OUTSIDE_JSON", "UNKNOWN_TOOL", "UNKNOWN_HANDLE", "STALE_RENDER",
            "INVALID_JSON", "INVALID_ENVELOPE", "INVALID_ARGS", "TOOL_NOT_IN_TRACK"} <= codes
    assert "STALE_OBSERVATION" not in codes  # every action answers the latest observation
    assert {"action_invalid_client_action_id", "action_invalid_client_observation_id"} <= names


def test_protocol_h_actions_verbatim():
    h = SECTION_H_EXAMPLES
    split = h.index("**Example 2")
    doc_actions = [re.findall(r"```json\n(.*?)\n```", part, re.S) for part in (h[:split], h[split:])]
    doc_obs = [re.findall(r"```text\n(.*?)\n```", part, re.S) for part in (h[:split], h[split:])]
    for i, name in enumerate(["episode_protocol_h_example1", "episode_protocol_h_example2"]):
        ep = next(c for c in ALL if c["name"] == name)
        assert [s["action_raw"] for s in ep["steps"]] == doc_actions[i]
        assert [s["observation_text"] for s in ep["steps"]] == doc_obs[i][:len(ep["steps"])]


@pytest.mark.parametrize("name, raw, context, expect", ACTION_CASES, ids=[c[0] for c in ACTION_CASES])
def test_envelope_stage(name, raw, context, expect):
    stage = None if expect["ok"] else expect["stage"]
    if stage == "text":
        with pytest.raises(WireError):  # never a single bare JSON object
            loads_strict(raw)
        return
    text = _single_object_text(raw)
    if stage == "envelope":
        with pytest.raises(WireError) as ei:
            ActionEnvelope.from_json(text)
        assert ei.value.code == expect["error_code"]
        return
    env = _envelope(text)
    if expect["ok"]:
        assert env.to_dict() == expect["envelope"]


@pytest.mark.parametrize("name, raw, context, expect", ACTION_CASES, ids=[c[0] for c in ACTION_CASES])
def test_args_stage_against_fake_specs(name, raw, context, expect):
    if not expect["ok"] and expect["stage"] in ("text", "envelope"):
        return
    env = _envelope(_single_object_text(raw))
    spec = FAKE_TOOL_SPECS.get(env.tool) or TOOL_SPECS.get(env.tool)
    if spec is None:  # an unknown tool has no schema: the args stage is skipped, it fails at resolve
        assert not expect["ok"] and (expect["stage"], expect["error_code"]) == ("resolve", "UNKNOWN_TOOL")
        return
    errors = list(jsonschema.Draft202012Validator(spec.args_schema).iter_errors(env.args))
    assert bool(errors) == (not expect["ok"] and expect["stage"] == "args")


def _reference_resolve(env: ActionEnvelope, ctx: dict) -> str | None:
    """Test-only resolver: enough to confirm each fixture's single fault. Not the runtime's implementation."""
    if env.tool not in TOOLS:
        return "UNKNOWN_TOOL"
    need = TOOLS[env.tool]
    rank = {"T0": 0, "T1": 1, "T2": 2}
    if (need == "edit" and not ctx["edit"]) or (need in rank and rank[need] > rank[ctx["track"]]):
        return "TOOL_NOT_IN_TRACK"
    a = env.args
    try:
        if "render_id" in a:
            r = ctx["renders"].get(str(Handle.parse(a["render_id"])))
            if r is None:
                return "UNKNOWN_HANDLE"
            if r["scene_rev"] != ctx["scene_rev"]:
                return "STALE_RENDER"
            if any(str(m) not in r["marks"] for m in a.get("marks", [])):
                return "UNKNOWN_HANDLE"
        refs = [a[k] for k in ("source", "handle") if k in a] + [g["handle"] for g in a.get("grounding", [])]
        for s in refs:
            h = Handle.parse(s)
            if h.kind == "ps":
                ps = ctx["proposal_sets"].get(str(h.parent or h))
                if ps is None:
                    return "UNKNOWN_HANDLE"
                if ps["scene_rev"] != ctx["scene_rev"]:
                    return "STALE_PROPOSAL"
            elif h.kind in ("sel", "obj") and str(h) not in ctx["handles"]:
                return "UNKNOWN_HANDLE"
            elif h.kind == "prev" and str(h) not in ctx["previews"]:
                return "UNKNOWN_HANDLE"
    except HandleError:
        return "UNKNOWN_HANDLE"
    return None


@pytest.mark.parametrize("name, raw, context, expect", ACTION_CASES, ids=[c[0] for c in ACTION_CASES])
def test_resolve_stage_consistent(name, raw, context, expect):
    if not expect["ok"] and expect["stage"] != "resolve":
        return
    env = _envelope(_single_object_text(raw))
    got = _reference_resolve(env, context)
    assert got == (None if expect["ok"] else expect["error_code"])


@pytest.mark.parametrize("case", load_golden("observation"), ids=lambda c: c["name"])
def test_observation_fixtures(case):
    if case["expect"]["ok"]:
        o = Observation.from_json(case["observation"])
        assert o.to_dict() == case["observation"]
        assert Observation.from_json(o.to_json()) == o
    else:
        with pytest.raises(WireError) as ei:
            Observation.from_json(case["observation"])
        assert ei.value.code == case["expect"]["error_code"]


def test_manual_mode_action_list():
    lines = golden_actions_jsonl()
    assert len(lines) >= 7 and all(isinstance(s, str) and s for s in lines)
    assert GOLDEN_DIR.is_dir()


# ------------------------------------------------------------------------------------------------ batches
BATCH_CASES = load_golden("batch")


def test_batch_cases_present():
    names = {c["name"] for c in BATCH_CASES}
    assert {"batch_valid_two_views", "batch_valid_five", "batch_invalid_prose_between",
            "batch_invalid_self_written_observation", "batch_invalid_array", "batch_invalid_max_batch_one"} <= names
    codes = {c["expect"].get("error_code") for c in BATCH_CASES}
    assert {"PROSE_OUTSIDE_JSON", "INVALID_ENVELOPE", "INVALID_JSON", "MULTIPLE_ACTIONS"} <= codes
    assert "BATCH_TOO_LONG" not in codes  # no batch-size limit


@pytest.mark.parametrize("case", BATCH_CASES, ids=lambda c: c["name"])
def test_batch_fixtures_against_the_parser(case):
    from point_cloud_skill.runtime.errors import ProtocolError
    from point_cloud_skill.runtime.protocol import parse_reply

    exp = case["expect"]
    if exp["ok"]:
        envs = parse_reply(case["raw"], case["max_batch"])
        cap = case["max_batch"]
        assert [e.to_dict() for e in envs] == exp["envelopes"] and 1 <= len(envs) <= (cap or len(envs))
        for d in exp["envelopes"]:
            ActionEnvelope.from_dict(d)
    else:
        with pytest.raises(ProtocolError) as ei:
            parse_reply(case["raw"], case["max_batch"])
        assert (ei.value.stage, ei.value.code.value) == (exp["stage"], exp["error_code"])
