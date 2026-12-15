"""Specs: protocol tool-table coverage (:mod:`point_cloud_skill.tools.protocol_table`), track/edit gating, handle schemas,
golden actions through the runtime validator with the real specs (cross-checked against the test stub specs), and
the prompt reference."""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

from point_cloud_skill.contracts import HANDLE_ARG_SCHEMA, ToolSpec
from point_cloud_skill.runtime.errors import ProtocolError
from point_cloud_skill.runtime.interfaces import ToolRegistryLike, spec_table
from point_cloud_skill.runtime.protocol import ResolveContext, tool_enabled, validate_action
from point_cloud_skill.testing.golden import load_golden
from point_cloud_skill.tools import PROMPT_META, TOOL_SPECS, UNAVAILABLE, ToolRegistry, promptdoc
from point_cloud_skill.tools.protocol_table import PROTOCOL_TOOLS

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "runtime"))
from rt_stub_specs import STUB_SPECS  # noqa: E402

GOLDEN_DOC = Path(__file__).parent / "golden" / "promptdoc_T1_edit.md"


def _protocol_table() -> dict[str, tuple[set[str], str]]:
    """Tool name -> (arg names, track) of the protocol's section F table."""
    return {t.name: (set(t.args), t.track) for t in PROTOCOL_TOOLS}


def test_registry_is_tool_registry_like_and_default_signature():
    reg = ToolRegistry.default("T1", False)
    assert isinstance(reg, ToolRegistryLike)
    assert list(inspect.signature(ToolRegistry.default).parameters) == ["track", "edit"]
    assert (reg.track, reg.edit) == ("T1", False)
    with pytest.raises(ValueError):
        ToolRegistry("T3")


def test_specs_match_protocol_section_f():
    table = _protocol_table()
    assert len(table) == 25 and set(table) == set(TOOL_SPECS)  # including view.ego and storage.*
    for name, (args, track) in table.items():
        spec = TOOL_SPECS[name]
        props = set(spec.args_schema["properties"])
        assert args <= props | {"handle"}, (name, args - props)
        want = {"T0": {"T0", "T1", "T2"}, "T1": {"T1", "T2"}, "edit": {"T0", "T1", "T2"}, "all": {"T0", "T1", "T2"}}
        assert spec.tracks == frozenset(want[track]), name
        assert PROMPT_META[name].track == track


def test_specs_returns_every_track_and_edit_gating():
    """specs() has every track's tools; every edit.* needs the edit flag."""
    for track in ("T0", "T1", "T2"):
        for edit in (False, True):
            reg = ToolRegistry.default(track, edit)
            assert set(reg.specs()) == set(TOOL_SPECS) == set(spec_table(reg))
            for name, s in reg.specs().items():
                if name.startswith("edit."):
                    assert tool_enabled(s, track, True) and not tool_enabled(s, track, False)
    t0 = ToolRegistry.default("T0", False).enabled_specs()
    assert set(t0) == {"view.preset", "view.set", "view.orbit", "view.ego", "view.crop", "select.pick",
                       "select.save", "select.show", "storage.delete", "storage.regenerate", "answer.final"}
    assert set(ToolRegistry.default().enabled_specs()) == set(TOOL_SPECS)  # the default: every tool


def _walk(schema, path=""):
    yield path, schema
    for k in ("properties",):
        for name, sub in schema.get(k, {}).items():
            yield from _walk(sub, f"{path}.{name}")
    if "items" in schema:
        yield from _walk(schema["items"], path + "[]")
    for k in ("oneOf", "anyOf", "allOf"):
        for i, sub in enumerate(schema.get(k, [])):
            yield from _walk(sub, f"{path}<{k}{i}>")


def test_handle_args_use_the_contract_schema_and_args_are_closed():
    for name, spec in TOOL_SPECS.items():
        assert spec.args_schema["additionalProperties"] is False, name
        for path, s in _walk(spec.args_schema):
            if s.get("format") == "pch-handle":
                assert s == HANDLE_ARG_SCHEMA, (name, path)
            if s.get("type") == "object" and "properties" in s:
                assert s.get("additionalProperties") is False, (name, path)
        assert len(spec.semantics.splitlines()) <= 4
        ToolSpec.from_dict(spec.to_dict())


def test_specs_agree_with_runtime_stub_specs():
    """Names, tracks, edit gating and required args agree with the stub specs the goldens were validated with."""
    assert set(STUB_SPECS) == set(TOOL_SPECS)
    for name, stub in STUB_SPECS.items():
        real = TOOL_SPECS[name]
        assert real.tracks == stub.tracks, name
        for t in ("T0", "T1", "T2"):
            for e in (False, True):
                assert tool_enabled(real, t, e) == tool_enabled(stub, t, e), (name, t, e)
        assert set(real.args_schema["required"]) == set(stub.args_schema["required"]), name
        extra = set(real.args_schema["properties"]) - set(stub.args_schema["properties"])
        assert not extra, (name, extra)


CASES = [(c["name"], c["raw"], c["context"], c["expect"]) for c in load_golden("action")]
for _ep in load_golden("episode"):
    for _i, _s in enumerate(_ep["steps"]):
        CASES.append((f"{_ep['name']}[{_i}]", _s["action_raw"], _s["context"], _s["expect"]))


@pytest.mark.parametrize("name, raw, context, expect", CASES, ids=[c[0] for c in CASES])
def test_golden_actions_with_real_specs(name, raw, context, expect):
    """Every golden action passes the validator with the real specs at its expected stage and code."""
    ctx = ResolveContext.from_golden(context, ToolRegistry.default(context["track"], context["edit"]).specs())
    if expect["ok"]:
        va = validate_action(raw, ctx)
        assert va.envelope.to_dict() == expect["envelope"]
    else:
        with pytest.raises(ProtocolError) as ei:
            validate_action(raw, ctx)
        assert (ei.value.stage, ei.value.code.value) == (expect["stage"], expect["error_code"]), ei.value.message


@pytest.mark.parametrize("tool, args", [
    ("view.set", {"eye": [0, 0, 5], "target": [0, 0, 0]}),                                  # neither fov nor ortho
    ("view.set", {"eye": [0, 0, 5], "target": [0, 0, 0], "fov_v_deg": 50, "ortho_height_m": 3}),
    ("view.crop", {"box": {"min": [0, 0, 0], "max": [1, 1, 1]}, "clear": True}),
    ("view.crop", {}),
    ("candidate.inspect", {"render_id": "r:1", "marks": [1], "handles": ["sel:1"]}),
    ("candidate.inspect", {"marks": [1]}),
    ("candidate.inspect", {"render_id": "r:1", "marks": [0]}),                                # marks start at 1
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "near", "frame": "world"}),  # no threshold
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "along", "frame": "world"}),  # no axis
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "along", "axis": "+x", "frame": "camera:r:1"}),
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "left_of", "frame": "world"}),
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "above", "frame": "world", "axis": "+x"}),
    ("relation.query", {"a": "sel:1", "b": "sel:1", "predicate": "above", "frame": "camera:r:0"}),
    ("edit.transform", {"handle": "sel:1"}),                                                 # no-op
    ("edit.transform", {"handle": "sel:1", "translate": [1, 0, 0], "variants": ["clean"]}),
    ("view.preset", {"preset": "top", "variants": ["clean", "marked", "clean"]}),
    ("answer.final", {"answer": "x", "grounding": [], "confidence": 1.5, "limitations": ""}),
    ("select.save", {"source": "prev:1", "name": ""}),
])
def test_schema_rejects_invalid_args(tool, args):
    ctx = ResolveContext(track="T1", edit=True, scene_rev=0, latest_observation="o:1", specs=TOOL_SPECS,
                         persistent=frozenset())
    raw = {"protocol": "pch/1", "tool": tool, "args": args}
    with pytest.raises(ProtocolError) as ei:
        validate_action(raw, ctx)
    assert (ei.value.stage, ei.value.code.value) == ("args", "INVALID_ARGS"), ei.value.message


# ------------------------------------------------------------------------------------------------ prompt doc

def test_promptdoc_is_deterministic_and_within_budget():
    reg = ToolRegistry.default("T1", True)
    a, b = promptdoc.render(reg), promptdoc.render(ToolRegistry.default("T1", True))
    assert a == b
    # A size guard for the generated reference (3.5 chars/token, conservative): the full T1 set with select.grow,
    # region and the storage tools is ~1,650.
    assert promptdoc.estimate_tokens(a) < 1800, promptdoc.estimate_tokens(a)


def test_promptdoc_golden_snapshot():
    """Regenerate with ``python -c "from point_cloud_skill.tools import *; print(promptdoc.render(ToolRegistry('T1', True)),
    end='')" > tests/tools/golden/promptdoc_T1_edit.md`` after an intended spec change."""
    assert promptdoc.render(ToolRegistry.default("T1", True)) == GOLDEN_DOC.read_text()


@pytest.mark.parametrize("track, edit", [("T0", False), ("T0", True), ("T1", False), ("T1", True), ("T2", False)])
def test_promptdoc_lists_exactly_the_enabled_available_tools(track, edit):
    reg = ToolRegistry.default(track, edit)
    doc = promptdoc.render(reg)
    listed = set(re.findall(r"^\| `([a-z_]+\.[a-z_]+)` \|", doc, re.M))
    want = {n for n in reg.enabled_specs() if promptdoc.is_listed(PROMPT_META[n], reg.prompt_options)}
    assert "view.ego" not in want  # listed only under the prompt option ego_pose
    assert listed == want
    assert ("select.grow" in doc) == (track != "T0") and ("region?" in doc) == (track != "T0")   # Stage 2
    assert not UNAVAILABLE and set(UNAVAILABLE) == {n for n, m in PROMPT_META.items() if not m.listed}
    assert (f"track {track}" in doc) and (("edit on" in doc) == edit)
    for name in listed:   # every documented arg exists in the schema; every non-hidden arg is documented
        row = next(line for line in doc.splitlines() if line.startswith(f"| `{name}` |"))
        props = set(TOOL_SPECS[name].args_schema["properties"]) - set(PROMPT_META[name].hidden_args)
        shown = set(re.findall(r"`([a-z_]+)\??(?::|`)", row.split(" | ")[1]))
        assert shown == props, (name, shown ^ props)
        assert TOOL_SPECS[name].summary.replace("|", "\\|") in row
