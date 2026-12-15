"""The skill's generated tool references and the examples and claims in the skill text.

- ``references/<family>.md`` must equal what :mod:`point_cloud_skill.tools.refdoc` generates from the tool schemas
  (regenerate with ``python -m point_cloud_skill.tools.refdoc`` after a spec change).
- Every schema argument is described, no description names an argument the schema lacks, and every example action
  in the references and in ``references/EXAMPLES.md`` passes the validator.
- SKILL.md's tool list is what the generator makes from the schemas; SKILL.md links every reference file, and names only commands, flags and error
  codes that exist.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from point_cloud_skill.cli.main import COMMANDS, build_parser
from point_cloud_skill.contracts import ERROR_CODES
from point_cloud_skill.questions import BENCHES
from point_cloud_skill.runtime.protocol import validate_args
from point_cloud_skill.tools import refdoc
from point_cloud_skill.tools.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / refdoc.SKILL_DIR
SKILL_MD = SKILL / "SKILL.md"
EXAMPLES_MD = SKILL / "references" / "EXAMPLES.md"
README = REPO / "README.md"


def _validate(action: dict) -> None:
    assert set(action) <= {"tool", "args", "memo", "protocol"}, action
    assert action["tool"] in TOOL_SPECS, action["tool"]
    validate_args(TOOL_SPECS[action["tool"]], action["args"])   # raises ProtocolError when invalid


def test_reference_files_are_current():
    stale = refdoc.stale_files(REPO)
    assert not stale, f"stale reference files {stale}: run python -m point_cloud_skill.tools.refdoc"


def test_every_tool_is_documented_in_its_family():
    assert set(refdoc.DOCS) == set(TOOL_SPECS)
    assert {refdoc.family_of(n) for n in TOOL_SPECS} == set(refdoc.FAMILIES)
    files = refdoc.render_all()
    for name in TOOL_SPECS:
        assert f"\n## {name}\n" in files[f"{refdoc.family_of(name)}.md"], name


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_arguments_match_the_schema(name):
    props = set(TOOL_SPECS[name].args_schema.get("properties", {}))
    doc = refdoc.DOCS[name]
    assert set(doc.args) == props, f"{name}: described {sorted(doc.args)} vs schema {sorted(props)}"
    assert set(doc.types) <= props, f"{name}: display types for unknown args {set(doc.types) - props}"


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_reference_example_is_a_valid_action(name):
    ex = refdoc.DOCS[name].example
    assert ex["tool"] == name
    _validate(ex)


def _example_actions() -> list[dict]:
    out = []
    for line in EXAMPLES_MD.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith('{"tool"'):
            out.append(json.loads(line))
    return out


def test_examples_md_actions_are_valid():
    actions = _example_actions()
    assert len(actions) >= 15
    for a in actions:
        _validate(a)


def test_examples_md_has_no_local_paths():
    text = EXAMPLES_MD.read_text(encoding="utf-8")
    for bad in ("/home/", "/media/", "C:\\Users", ".claude/worktrees"):
        assert bad not in text, bad


def test_skill_md_tool_list_is_generated_from_the_schemas(tmp_path):
    assert set(refdoc.BRIEF) == set(TOOL_SPECS)
    text = SKILL_MD.read_text(encoding="utf-8")
    assert set(re.findall(r"^- `([a-z]+\.[a-z_]+)`: ", text, flags=re.M)) == set(TOOL_SPECS)
    shared = refdoc.shared_args()
    for name, spec in TOOL_SPECS.items():
        sig = refdoc.signature(name)
        assert sig in text, name
        named = {n for tools, names in shared.items() if name in tools for n in names}
        named |= set(re.findall(r"(?:^`\{|, )([a-z_]+)\??: ", sig))
        assert set(spec.args_schema.get("properties", {})) <= named, name
    assert "role: target|reference|other" in refdoc.signature("answer.final")
    # an edited list is stale, and writing restores it
    skill = tmp_path / refdoc.SKILL_DIR / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(text.replace("role: target|reference|other", "role: target|anchor"), encoding="utf-8")
    assert "SKILL.md" in refdoc.stale_files(tmp_path)
    refdoc.write_all(tmp_path)
    assert refdoc.stale_files(tmp_path) == [] and skill.read_text(encoding="utf-8") == text


def test_skill_md_tool_list_follows_a_schema_change(monkeypatch):
    from dataclasses import replace

    spec = TOOL_SPECS["measure.height"]
    props = {**spec.args_schema["properties"], "ceiling": {"enum": ["flat", "sloped"]}}
    monkeypatch.setitem(TOOL_SPECS, "measure.height",
                        replace(spec, args_schema={**spec.args_schema, "properties": props}))
    assert "ceiling?: flat|sloped" in refdoc.signature("measure.height")
    text = SKILL_MD.read_text(encoding="utf-8")
    assert refdoc.with_tool_list(text) != text


def test_skill_md_links_every_reference_file():
    text = SKILL_MD.read_text(encoding="utf-8")
    for fam in refdoc.FAMILIES:
        assert f"(references/{fam}.md)" in text, fam
        assert (SKILL / "references" / f"{fam}.md").is_file()
    assert "(references/EXAMPLES.md)" in text


def test_skill_md_error_codes_exist():
    text = SKILL_MD.read_text(encoding="utf-8")
    placeholders = {"BENCH", "DATASET", "FOLDER", "PATH", "SCENE"}
    named = {c for c in re.findall(r"`([A-Z][A-Z_]{3,})`", text) if c not in placeholders and not c.startswith("PCS_")}
    assert named, "no error codes found"
    assert named <= set(ERROR_CODES), named - set(ERROR_CODES)


def _option_strings() -> dict[str, set[str]]:
    ap = build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    return {name: {o for act in p._actions for o in act.option_strings} for name, p in sub.choices.items()}


@pytest.mark.parametrize("path", [SKILL_MD, EXAMPLES_MD, README], ids=lambda p: p.name)
def test_documented_commands_and_flags_exist(path):
    opts = _option_strings()
    text = path.read_text(encoding="utf-8")
    calls = re.findall(r"\bpcs ([a-z]+)((?: (?:--[a-z-]+|[A-Za-z0-9_./:<>-]+))*)", text)
    assert calls
    for cmd, rest in calls:
        if cmd not in COMMANDS:
            continue   # prose such as "pcs never deletes"
        for flag in re.findall(r"--[a-z-]+", rest):
            assert flag in opts[cmd], f"{path.name}: pcs {cmd} has no {flag}"
    for cmd in re.findall(r"`pcs ([a-z]+)", text):
        assert cmd in COMMANDS, f"{path.name}: unknown command pcs {cmd}"


def test_readme_links_and_anchors_resolve():
    """Every link and picture of the README that points into this repository exists; every ``#anchor`` is defined."""
    text = README.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"(?:href|src)=\"([^\"]+)\"", text)
    local = [x for x in links if not re.match(r"https?://", x)]
    assert local
    anchors = set(re.findall(r"<a id=\"([^\"]+)\"></a>", text))
    for link in local:
        path, _, anchor = link.partition("#")
        assert path or anchor in anchors, f"README.md: no anchor #{anchor}"
        assert not path or (REPO / path).exists(), f"README.md: {path} does not exist"


def test_readme_names_the_benchmarks_and_tool_count():
    text = README.read_text(encoding="utf-8")
    table = text.split("| `--bench` |", 1)[1].split("\n\n", 1)[0]
    assert set(re.findall(r"`([a-z0-9]+)`(?=[,| ])", table)) >= set(BENCHES)
    assert f"has all {len(TOOL_SPECS)}:" in text
