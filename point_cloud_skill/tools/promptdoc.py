"""Prompt-facing tool reference generated from the tool specs.

``render(registry)`` returns the compact signature table plus semantic notes for the registry's ``track`` and
``edit`` flag (and its ``prompt_options`` flags, e.g. ``mask3d``). Arg names, optionality, enums and numeric
ranges come from each ``args_schema`` (the validator's source of truth), the semantics cell from ``ToolSpec.summary``
followed by ``ToolSpec.semantics`` (inlined in the row, which saves a separate notes list), so the prompt and the
validator cannot diverge. Only presentation comes from ``PROMPT_META`` (handle kinds, defaults, args/tools whose backend
is not available yet, tools listed only under a prompt option). Output is deterministic. The table has no Track column:
the heading names the track and only enabled tools are
listed.
"""

from __future__ import annotations

import math
from typing import Any

from point_cloud_skill.contracts import HANDLE_FORMAT

#: No image-cap wording (the harness sets no image limit; a run that sets one gets the
#: ``opt:image_limits`` lines of section D).
_HEADER = ("Render tools return 1 image (`marked` if a proposal set is active, else `clean`); "
           "`variants:[\"clean\",\"marked\"]` gives 2.")
#: The ``markers`` arg of the view tools, stated once; listed bare in their rows.
_MARKERS = ("View `markers`: ≤8 world points `[[x,y,z],…]` drawn as magenta crosshairs `m1`…; results give each "
            "`pixel` (null: off-screen) and `occluded`.")


def _num(v: float) -> str:
    return f"{v:g}"


def _is_handle(s: dict[str, Any]) -> bool:
    return s.get("format") == HANDLE_FORMAT


def type_text(s: dict[str, Any]) -> str:
    """Compact display type of one arg schema."""
    if _is_handle(s):
        return "handle"
    if "enum" in s:
        return "|".join(f'"{v}"' if isinstance(v, str) else str(v) for v in s["enum"])
    if "const" in s:
        return "true" if s["const"] is True else repr(s["const"])
    if "oneOf" in s:
        return "|".join(type_text(o) for o in s["oneOf"])
    t = s.get("type")
    if t == "object":
        props = s.get("properties", {})
        if set(props) == {"min", "max"}:
            return "box"
        if set(props) == {"ego"}:
            return "{ego}"
        return "object"
    if t == "array":
        it = s.get("items", {})
        if it.get("type") == "number" and s.get("minItems") == 3 == s.get("maxItems"):
            return "vector"
        if it.get("type") == "integer" and s.get("minItems") == 2 == s.get("maxItems"):
            return "pixel"
        inner = type_text(it) if it else "any"
        if it.get("type") == "integer":
            inner = "int"
        rng = ""
        if "minItems" in s or "maxItems" in s:
            rng = f" ({s.get('minItems', 0)}..{s['maxItems']})" if "maxItems" in s else ""
        return f"[{inner}]{rng}"
    if t in ("number", "integer"):
        lo, hi = s.get("minimum"), s.get("maximum")
        if lo is not None and hi is not None:
            return f"{_num(lo)}..{_num(hi)}"
        return "int" if t == "integer" else "number"
    if t == "string":
        if s.get("pattern", "").startswith("^(world|"):
            return '"world"|"camera:r:n"'
        return "string"
    if t == "boolean":
        return "bool"
    return "any"


def _frame_text(s: dict[str, Any]) -> str | None:
    one = s.get("oneOf")
    if one and any(o.get("type") == "object" and "ego" in o.get("properties", {}) for o in one):
        return "frame"
    return None


def signature(spec: Any, meta: Any, options: tuple[str, ...] | frozenset[str] = ()) -> str:
    """The args column for one tool: ``name?: type (note)``, comma-separated, plus combination rules. ``options``
    are the run's prompt option flags; ``meta.opt_arg_types[flag]`` overrides display types under a flag."""
    schema = spec.args_schema
    req = set(schema.get("required", []))
    arg_types = dict(meta.arg_types)
    for flag, over in getattr(meta, "opt_arg_types", {}).items():
        if flag in options:
            arg_types.update(over)
    parts = []
    for name, s in schema.get("properties", {}).items():
        if name in meta.hidden_args:
            continue
        t = arg_types[name] if name in arg_types else (_frame_text(s) or type_text(s))
        note = meta.arg_notes.get(name)
        sig = f"{name}{'' if name in req else '?'}" + (f": {t}" if t else "")
        parts.append(f"`{sig}`" + (f" ({note})" if note else ""))
    rules = []
    for key, word in (("oneOf", "exactly one of"), ("anyOf", "at least one of")):
        alts = schema.get(key)
        if alts and all("required" in a for a in alts):
            rules.append(word + " " + " / ".join("+".join(a["required"]) for a in alts))
    text = ", ".join(parts) if parts else "`{}`"
    if rules:
        text += "; " + "; ".join(rules)
    return text.replace("|", "\\|")


def is_listed(meta: Any, options: tuple[str, ...] | frozenset[str] = ()) -> bool:
    """Whether a tool with prompt metadata ``meta`` is listed for a run with these prompt option flags (``listed``,
    and ``requires_option`` among the flags when set)."""
    req = getattr(meta, "requires_option", None)
    return bool(meta.listed) and (req is None or req in options)


def tool_rows(registry: Any) -> list[tuple[str, str, str, str]]:
    """``(name, args, summary, track)`` for every enabled, listed tool, in protocol table order."""
    rows = []
    options = tuple(getattr(registry, "prompt_options", ()) or ())
    for name, spec in registry.enabled_specs().items():
        meta = registry.prompt_meta(name)
        if not is_listed(meta, options):
            continue
        text = f"{spec.summary} {spec.semantics}" if spec.semantics else spec.summary
        rows.append((name, signature(spec, meta, options), text.replace("|", "\\|"), meta.track))
    return rows


def render(registry: Any) -> str:
    """The section F tool reference for ``registry.track``/``registry.edit`` (markdown, deterministic)."""
    rows = tool_rows(registry)
    header = _HEADER
    if any("`markers?`" in a for _, a, _, _ in rows):
        header += " " + _MARKERS
    head = [f"## F. Tool reference (track {registry.track}, edit {'on' if registry.edit else 'off'})", "",
            header, "", "| Tool | Args | Semantics |", "|---|---|---|"]
    body = [f"| `{n}` | {a} | {s} |" for n, a, s, _ in rows]
    return "\n".join(head + body) + "\n"


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for budgeting the prompt: one token per 3.5 characters (no tokenizer is
    installed; dense markdown with symbols tokenises at roughly 3.5-4 characters per token)."""
    return math.ceil(len(text) / 3.5)
