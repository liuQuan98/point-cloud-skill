"""The skill folder against the Agent Skills specification and its own links: SKILL.md frontmatter (only the standard
fields; ``name`` follows the naming rule and equals the folder name; length limits of ``description`` and
``compatibility``; ``metadata`` maps strings to strings), the body size guard, relative links in SKILL.md and
``references/*.md`` that resolve inside the skill folder, the ``.claude/skills`` symlink to the canonical copy, and the
tool table against the tools pcs really has."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / ".agents" / "skills" / "point-cloud-skill"
SKILL_MD = SKILL_DIR / "SKILL.md"
CLAUDE_LINK = REPO / ".claude" / "skills" / "point-cloud-skill"
#: Frontmatter fields the skill uses (the specification's standard fields; ``allowed-tools`` is experimental and left
#: out on purpose, and agent-specific fields would break portability).
ALLOWED_FIELDS = {"name", "description", "license", "compatibility", "metadata"}
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
FAMILIES = ("view", "candidate", "select", "measure", "relation", "edit", "storage", "answer")


def _split() -> tuple[dict, str]:
    text = SKILL_MD.read_text(encoding="utf-8")
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", text, re.S)
    assert m, "SKILL.md must start with a YAML frontmatter block between '---' lines"
    meta = yaml.safe_load(m.group(1))
    assert isinstance(meta, dict), "the frontmatter must be a YAML mapping"
    return meta, m.group(2)


def test_frontmatter_fields():
    meta, _ = _split()
    assert set(meta) <= ALLOWED_FIELDS, f"non-standard frontmatter fields: {sorted(set(meta) - ALLOWED_FIELDS)}"
    assert {"name", "description"} <= set(meta)


def test_name_rule_and_folder():
    meta, _ = _split()
    name = meta["name"]
    assert isinstance(name, str) and 1 <= len(name) <= 64
    assert NAME_RE.match(name), f"{name!r}: lowercase letters, digits and single hyphens, no hyphen at either end"
    assert name == SKILL_DIR.name


def test_lengths_and_types():
    meta, _ = _split()
    desc = meta["description"]
    assert isinstance(desc, str) and 1 <= len(desc.strip()) and len(desc) <= 1024, len(desc)
    assert re.search(r"\buse when\b", desc, re.I), "the description says when to use the skill"
    if "compatibility" in meta:
        assert isinstance(meta["compatibility"], str) and 1 <= len(meta["compatibility"]) <= 500
    if "license" in meta:
        assert isinstance(meta["license"], str) and meta["license"].strip()
    if "metadata" in meta:
        md = meta["metadata"]
        assert isinstance(md, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in md.items()), md


def test_body_size_guard():
    _, body = _split()
    n = len(body.splitlines())
    assert n <= 500, f"SKILL.md body has {n} lines; move material to references/"
    size = len(body.encode("utf-8"))
    assert size <= 21_000, f"SKILL.md body has {size} bytes; agents read all of it, so trim it or use references/"


# ---------------------------------------------------------------------------------------------- links
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _relative_links(md: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)   # code blocks hold no links
    out = []
    for target in LINK_RE.findall(text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("#"):
            continue                                   # URLs, mailto:, in-page anchors
        out.append(target)
    return out


def _md_files() -> list[Path]:
    return [SKILL_MD, *sorted((SKILL_DIR / "references").glob("*.md"))]


@pytest.mark.parametrize("md", _md_files(), ids=lambda p: p.relative_to(SKILL_DIR).as_posix())
def test_relative_links_resolve_inside_the_skill(md):
    bad = []
    for target in _relative_links(md):
        path = target.split("#", 1)[0]
        dest = (md.parent / path).resolve()
        if not dest.exists():
            bad.append(f"{target} (missing)")
        elif SKILL_DIR.resolve() not in (dest, *dest.parents):
            bad.append(f"{target} (outside the skill folder)")
        if Path(path).is_absolute() or "\\" in path:
            bad.append(f"{target} (not a relative POSIX path)")
    assert not bad, f"{md.name}: broken links: {bad}"


def test_every_tool_family_has_a_linked_reference():
    links = {t.split("#", 1)[0] for t in _relative_links(SKILL_MD)}
    missing = [f for f in FAMILIES if f"references/{f}.md" not in links]
    assert not missing, f"SKILL.md links no reference file for {missing}"
    assert "references/EXAMPLES.md" in links


# ---------------------------------------------------------------------------------------------- location
def test_claude_skills_symlink_resolves_to_the_canonical_copy():
    if CLAUDE_LINK.is_file() and not CLAUDE_LINK.is_symlink():
        pytest.skip("checkout without symlink support: .claude/skills/point-cloud-skill arrived as a text file")
    assert CLAUDE_LINK.is_symlink(), ".claude/skills/point-cloud-skill must be a symlink to .agents/skills/..."
    target = os.readlink(CLAUDE_LINK)
    assert not Path(target).is_absolute(), f"the symlink must be relative, got {target}"
    assert CLAUDE_LINK.resolve() == SKILL_DIR.resolve()
    assert (CLAUDE_LINK / "SKILL.md").read_bytes() == SKILL_MD.read_bytes()


# ---------------------------------------------------------------------------------------------- tool table
def test_tool_list_matches_the_registry():
    from point_cloud_skill.tools.registry import ToolRegistry

    _, body = _split()
    section = body.split("## Tools at a glance", 1)[1].split("\n## ", 1)[0]
    listed = re.findall(r"^- `([a-z]+\.[a-z_]+)`: ", section, re.M)
    real = sorted(ToolRegistry().specs())
    assert sorted(listed) == real, (f"in SKILL.md only: {sorted(set(listed) - set(real))}; "
                                    f"in pcs only: {sorted(set(real) - set(listed))}")
    assert len(listed) == len(set(listed))
    assert sorted({t.split(".")[0] for t in real}) == sorted(FAMILIES)
