"""``pch/1`` action parser, args validator and resolver.

Validation runs in four stages; the first failing stage wins (format of ``point_cloud_skill/testing/golden_cases``):

1. ``text`` (:func:`extract_object`): raw text -> exactly one JSON value. One enclosing ```` ```json ```` fence is
   tolerated. ``INVALID_JSON`` (unparseable), ``MULTIPLE_ACTIONS`` (two or more objects or fences),
   ``PROSE_OUTSIDE_JSON`` (anything else outside the object). Nothing is ever repaired.
2. ``envelope`` (:func:`parse_action`): ``ACTION_SCHEMA`` -> ``INVALID_ENVELOPE``.
3. ``args`` (:func:`validate_args`): the tool's ``args_schema`` with ``ARGS_FORMAT_CHECKER`` -> ``INVALID_ARGS``.
   A ``pch-handle`` format failure is reported as ``UNKNOWN_HANDLE`` at the ``resolve`` stage, and
   only when the args have no other schema violation.
4. ``resolve`` (:func:`resolve_action`): ``UNKNOWN_TOOL``, ``TOOL_NOT_IN_TRACK``, ``UNKNOWN_HANDLE`` and the
   freshness codes. Renders and proposal sets are fresh only while ``scene_rev``
   (geometry) is unchanged; previews also expire 3 observations after creation.

An unknown tool has no schema, so the ``args`` stage is skipped for it and it fails at ``resolve``.

The envelope is ``{"tool", "args", "memo"?, "protocol"?}``. The engine numbers actions itself (``a:n``) and every
action answers the latest observation, so a client never sends ``action_id`` or ``observation_id`` (both are
``INVALID_ENVELOPE``).

**Action batches**: :func:`parse_reply` accepts any number of complete envelopes separated only by whitespace (one per
line; one enclosing fence tolerated); there is no batch-size limit unless a caller passes ``max_batch``. Anything else
is a whole-reply rejection with the usual text/envelope codes (plus ``BATCH_TOO_LONG``, stage ``text``, when an
explicit ``max_batch`` is exceeded). A JSON array is not a batch (``INVALID_ENVELOPE``). With ``max_batch == 1`` it is
exactly :func:`parse_action`.
"""

from __future__ import annotations

import contextvars
import difflib
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any, Container, Iterable, Mapping

import jsonschema
from jsonschema import validators

from point_cloud_skill.contracts import (
    ARGS_FORMAT_CHECKER,
    HANDLE_FORMAT,
    ActionEnvelope,
    ErrorCode,
    Handle,
    HandleError,
    ToolSpec,
    WireError,
)
from point_cloud_skill.contracts.wire import MEMO_MAX_CHARS
from point_cloud_skill.runtime.errors import ProtocolError

#: Previews expire this many observations after creation: the observation that announces a
#: preview is the first; after the model has seen 3 observations created after it, the preview is gone. Every action
#: of one batch shares the same clock (no observation is issued inside a batch).
PREVIEW_TTL_OBSERVATIONS = 3
#: An over-long ``memo`` is cut to its first 200 characters plus this mark ...
MEMO_ELLIPSIS = "…"
#: ... and the action's result carries this warning (``result.warnings``).
MEMO_TRUNCATED_WARNING = f"memo truncated to {MEMO_MAX_CHARS} characters"

# ----------------------------------------------------------------------------------------------------------------
# Stage 1: text


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


_DECODER = json.JSONDecoder(parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
_FENCE_OPEN = re.compile(r"\A```[ \t]*(json)?[ \t]*\r?\n", re.IGNORECASE)


def _decode_at(text: str, pos: int) -> tuple[Any, int] | None:
    """Strictly decode one JSON value starting exactly at ``pos``; None if that fails."""
    try:
        return _DECODER.raw_decode(text, pos)
    except (ValueError, RecursionError):
        return None


def _contains_object(text: str) -> bool:
    """True if some ``{`` in ``text`` starts a strictly decodable JSON object."""
    for m in re.finditer(r"\{", text):
        hit = _decode_at(text, m.start())
        if hit is not None and isinstance(hit[0], dict):
            return True
    return False


def _single_value(body: str, *, fenced: bool) -> Any:
    """Exactly one JSON value in ``body`` (no fence handling). Raises ProtocolError (stage ``text``)."""
    s = body.strip()
    if not s:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", "empty response: expected one JSON object")
    start = len(body) - len(body.lstrip())
    if s[0] in "{[":
        hit = _decode_at(body, start)
        if hit is None:
            msg = _json_error_message(s)
            raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"invalid JSON: {msg}")
        value, end = hit
        rest = body[end:]
        if rest.strip():
            if "```" in rest or _contains_object(rest):
                raise ProtocolError(ErrorCode.MULTIPLE_ACTIONS, "text",
                                    "more than one JSON object; send exactly one action per response")
            raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text",
                                "text after the JSON object; reply with the JSON object only")
        return value
    scalar = _decode_at(body, start)
    if scalar is not None and not body[scalar[1]:].strip():
        return scalar[0]  # a bare JSON scalar: valid JSON, rejected at the envelope stage
    # Leading prose: classify by what follows (never extract the object: no repairs).
    objects = 0
    i = 0
    while True:
        j = body.find("{", i)
        if j < 0:
            break
        hit = _decode_at(body, j)
        if hit is not None and isinstance(hit[0], dict):
            objects += 1
            i = hit[1]
        else:
            i = j + 1
    if objects == 0:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", "no JSON object found; reply with one pch/1 action")
    if objects > 1 or (not fenced and body.count("```") > 2):
        raise ProtocolError(ErrorCode.MULTIPLE_ACTIONS, "text",
                            "more than one JSON object; send exactly one action per response")
    raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text",
                        "prose outside the JSON object; reply with the JSON object only")


def _json_error_message(s: str) -> str:
    try:
        json.loads(s, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as e:
        return str(e)
    return "unparseable"  # pragma: no cover


def extract_object(raw: str) -> Any:
    """Stage ``text``: return the single JSON value in ``raw`` (an actor's whole response).

    Accepts the bare value, or one enclosing fence ```` ```json\\n...\\n``` ```` (```` ``` ```` without a language
    tag too), surrounded only by whitespace. Raises :class:`ProtocolError` with ``INVALID_JSON``,
    ``MULTIPLE_ACTIONS`` or ``PROSE_OUTSIDE_JSON``. The value may still be a non-object (that is an envelope error).
    """
    if not isinstance(raw, str):
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"expected text, got {type(raw).__name__}")
    text = raw.lstrip("﻿").strip()
    m = _FENCE_OPEN.match(text)
    if m is None:
        return _single_value(text, fenced=False)
    close = re.search(r"(?:\r?\n)```", text[m.end() - 1:])
    if close is None:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", "unterminated ``` fence")
    body_end = m.end() - 1 + close.start()
    body = text[m.end():body_end]
    after = text[m.end() - 1 + close.end():]
    if after.strip():
        if "```" in after or _contains_object(after):
            raise ProtocolError(ErrorCode.MULTIPLE_ACTIONS, "text",
                                "more than one fenced block or object; send exactly one action per response")
        raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text",
                            "text after the fenced JSON object; reply with the JSON object only")
    return _single_value(body, fenced=True)


# ----------------------------------------------------------------------------------------------------------------
# Stage 2: envelope


def _json_roundtrip(obj: Any) -> Any:
    try:
        return json.loads(json.dumps(obj, allow_nan=False), object_pairs_hook=_no_duplicates)
    except (TypeError, ValueError) as e:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"action is not pure JSON: {e}") from None


def envelope_from_value(obj: Any) -> ActionEnvelope:
    """``ActionEnvelope.from_dict`` with an over-long ``memo`` truncated first: the stored memo
    is its first :data:`MEMO_MAX_CHARS` characters plus "…", so a long memo never rejects the reply (or the batch).
    :func:`memo_truncated` tells the engine to add :data:`MEMO_TRUNCATED_WARNING`. Idempotent. Raises WireError."""
    memo = obj.get("memo") if isinstance(obj, dict) else None
    if isinstance(memo, str) and len(memo) > MEMO_MAX_CHARS:
        env = ActionEnvelope.from_dict({**obj, "memo": memo[:MEMO_MAX_CHARS]})
        return replace(env, memo=memo[:MEMO_MAX_CHARS] + MEMO_ELLIPSIS)
    return ActionEnvelope.from_dict(obj)


def memo_truncated(env: ActionEnvelope | None) -> bool:
    """Whether the parser truncated ``env.memo`` (:func:`envelope_from_value`)."""
    return env is not None and env.memo is not None and len(env.memo) > MEMO_MAX_CHARS


def parse_action(raw: str | bytes | dict[str, Any] | Any) -> ActionEnvelope:
    """Stages ``text`` and ``envelope``: raw text (or an already-parsed dict from a script) -> ``ActionEnvelope``.

    A dict is round-tripped through JSON first (tuples, NumPy values or NaN are rejected as ``INVALID_JSON``).
    Raises :class:`ProtocolError`.
    """
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"not UTF-8: {e}") from None
    obj = extract_object(raw) if isinstance(raw, str) else _json_roundtrip(raw)
    try:
        return envelope_from_value(obj)
    except WireError as e:
        raise ProtocolError(ErrorCode.INVALID_ENVELOPE, "envelope", e.message) from None
    except TypeError as e:  # pragma: no cover  (schema forbids unknown keys; kept as a guard)
        raise ProtocolError(ErrorCode.INVALID_ENVELOPE, "envelope", str(e)) from None


# ----------------------------------------------------------------------------------------------------------------
# Action batches

_ONE_PER_LINE = "reply with pch/1 action objects only, one per line"


def _batch_values(body: str, max_batch: int | None) -> list[Any]:
    """Stage ``text`` of a batch reply without fence handling: the JSON values of ``body``, separated only by
    whitespace. Raises ProtocolError (``INVALID_JSON``, ``PROSE_OUTSIDE_JSON``, ``MULTIPLE_ACTIONS`` for a second
    fence, ``BATCH_TOO_LONG``)."""
    s = body.strip()
    if not s:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", "empty response: expected pch/1 action objects")
    pos = len(body) - len(body.lstrip())
    if s[0] not in "{[":
        scalar = _decode_at(body, pos)
        if scalar is not None and not body[scalar[1]:].strip():
            return [scalar[0]]  # a bare JSON scalar: valid JSON, rejected at the envelope stage
        if not _contains_object(body):
            raise ProtocolError(ErrorCode.INVALID_JSON, "text", "no JSON object found; reply with pch/1 actions")
        raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text", f"prose before the JSON objects; {_ONE_PER_LINE}")
    values: list[Any] = []
    while True:
        hit = _decode_at(body, pos)
        if hit is None:
            where = f"object {len(values) + 1}: " if values else ""
            raise ProtocolError(ErrorCode.INVALID_JSON, "text",
                                f"invalid JSON: {where}{_json_error_message(body[pos:].strip())}")
        value, end = hit
        values.append(value)
        rest = body[end:]
        if not rest.strip():
            break
        nxt = end + len(rest) - len(rest.lstrip())
        if body[nxt] in "{[":
            pos = nxt
            continue
        if "```" in rest:
            raise ProtocolError(ErrorCode.MULTIPLE_ACTIONS, "text",
                                "more than one fenced block; put all actions in one fence (or none), one per line")
        raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text",
                            f"text between or after the JSON objects; {_ONE_PER_LINE}")
    if max_batch is not None and len(values) > max_batch:
        raise ProtocolError(ErrorCode.BATCH_TOO_LONG, "text",
                            f"{len(values)} action objects in one reply; at most {max_batch} are allowed, and none "
                            f"of them was run")
    return values


def split_reply(raw: str, max_batch: int | None = None) -> list[Any]:
    """Stage ``text`` of a reply that may hold a batch: the JSON values (each to be checked as an envelope), in
    order. ``max_batch == 1``: ``[extract_object(raw)]`` (exactly one object). Otherwise one or more values (at most
    ``max_batch`` when it is not None) separated only by whitespace, optionally inside one enclosing fence. Raises
    :class:`ProtocolError`."""
    if max_batch is not None and max_batch <= 1:
        return [extract_object(raw)]
    if not isinstance(raw, str):
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"expected text, got {type(raw).__name__}")
    text = raw.lstrip("﻿").strip()
    m = _FENCE_OPEN.match(text)
    if m is None:
        return _batch_values(text, max_batch)
    close = re.search(r"(?:\r?\n)```", text[m.end() - 1:])
    if close is None:
        raise ProtocolError(ErrorCode.INVALID_JSON, "text", "unterminated ``` fence")
    body = text[m.end():m.end() - 1 + close.start()]
    after = text[m.end() - 1 + close.end():]
    if after.strip():
        if "```" in after or _contains_object(after):
            raise ProtocolError(ErrorCode.MULTIPLE_ACTIONS, "text",
                                "more than one fenced block or an object outside the fence; put all actions in one "
                                "fence (or none), one per line")
        raise ProtocolError(ErrorCode.PROSE_OUTSIDE_JSON, "text", f"text after the fenced JSON; {_ONE_PER_LINE}")
    return _batch_values(body, max_batch)


def parse_reply(raw: str | bytes | dict[str, Any] | list[dict[str, Any]] | Any,
                max_batch: int | None = None) -> list[ActionEnvelope]:
    """Stages ``text`` and ``envelope`` for a whole reply: its envelopes in order (no limit unless ``max_batch`` is
    given). ``max_batch == 1`` or a dict (from a script): ``[parse_action(raw)]``. A Python ``list`` of dicts is a
    batch given as parsed objects (each round-tripped through JSON like a dict). Any object that fails the envelope
    rejects the whole reply (``INVALID_ENVELOPE``, naming the object); a JSON array in text is not accepted. Raises
    :class:`ProtocolError`; nothing is ever repaired."""
    if isinstance(raw, list):
        if not raw:
            raise ProtocolError(ErrorCode.INVALID_JSON, "text", "empty batch: expected pch/1 action objects")
        if max_batch is not None and len(raw) > max_batch:
            raise ProtocolError(ErrorCode.BATCH_TOO_LONG, "text",
                                f"{len(raw)} action objects in one reply; at most {max_batch} are allowed, and none "
                                f"of them was run")
        values = [_json_roundtrip(v) for v in raw]
        return _envelopes(values)
    if (max_batch is not None and max_batch <= 1) or not isinstance(raw, (str, bytes, bytearray)):
        return [parse_action(raw)]
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ProtocolError(ErrorCode.INVALID_JSON, "text", f"not UTF-8: {e}") from None
    return _envelopes(split_reply(raw, max_batch))


def _envelopes(values: list[Any]) -> list[ActionEnvelope]:
    """The envelope stage over the values of one reply (whole-reply rejection on the first bad object)."""
    out: list[ActionEnvelope] = []
    for k, v in enumerate(values, 1):
        where = f"object {k} of {len(values)}: " if len(values) > 1 else ""
        if isinstance(v, list):
            raise ProtocolError(ErrorCode.INVALID_ENVELOPE, "envelope",
                                f"{where}a JSON array is not accepted; send each action as its own object, one per "
                                f"line")
        try:
            out.append(envelope_from_value(v))
        except WireError as e:
            raise ProtocolError(ErrorCode.INVALID_ENVELOPE, "envelope", where + e.message) from None
        except TypeError as e:  # pragma: no cover  (schema forbids unknown keys; kept as a guard)
            raise ProtocolError(ErrorCode.INVALID_ENVELOPE, "envelope", where + str(e)) from None
    return out


# ----------------------------------------------------------------------------------------------------------------
# Stage 3: args

_HANDLE_HITS: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar("pch_handle_hits", default=None)
_BASE_FORMAT = jsonschema.Draft202012Validator.VALIDATORS["format"]


def _recording_format(validator: Any, fmt: Any, instance: Any, schema: Any) -> Any:
    errors = list(_BASE_FORMAT(validator, fmt, instance, schema))
    if fmt == HANDLE_FORMAT and isinstance(instance, str) and not errors:
        hits = _HANDLE_HITS.get()
        if hits is not None:
            hits.append(instance)
    yield from errors


_ArgsValidator = validators.extend(jsonschema.Draft202012Validator, {"format": _recording_format})
_VALIDATOR_CACHE: dict[int, tuple[dict, Any]] = {}


def _validator_for(schema: dict[str, Any]) -> Any:
    hit = _VALIDATOR_CACHE.get(id(schema))
    if hit is not None and hit[0] is schema:
        return hit[1]
    v = _ArgsValidator(schema, format_checker=ARGS_FORMAT_CHECKER)
    _VALIDATOR_CACHE[id(schema)] = (schema, v)
    return v


def _is_format_error(e: jsonschema.ValidationError) -> bool:
    """A ``pch-handle`` format failure, directly or as the only way a combinator branch could have matched."""
    if e.validator == "format":
        return True
    if e.validator in ("oneOf", "anyOf") and e.context:
        return any(c.validator == "format" for c in e.context)
    return False


@dataclass(frozen=True)
class ArgsCheck:
    """Result of the ``args`` stage: the handle strings found at ``pch-handle`` positions, in schema order."""

    handles: tuple[str, ...]


def args_usage(spec: ToolSpec) -> str:
    """The tool's arguments in one line, optional ones marked ``?``: ``view.preset {preset, projection?, ...}``."""
    schema = spec.args_schema
    req = set(schema.get("required", []))
    names = [n if n in req else f"{n}?" for n in schema.get("properties", {})]
    return f"{spec.name} {{{', '.join(names)}}}"


def closest_name(name: str, valid: Iterable[str]) -> str | None:
    """The valid name ``name`` was most likely meant to be, or None: the same letters in another spelling
    (``fovVDeg``), one name inside the other (``pitch_deg`` in ``d_pitch_deg``), else a close match by letters."""
    def plain(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    want, names = plain(name), sorted(valid)
    if not want:
        return None
    same = [n for n in names if plain(n) == want]
    if same:
        return same[0]
    inside = [n for n in names if min(len(want), len(plain(n))) >= 3 and (want in plain(n) or plain(n) in want)]
    if inside:
        return max(inside, key=lambda n: difflib.SequenceMatcher(None, want, plain(n)).ratio())
    return next(iter(difflib.get_close_matches(name.lower(), names, n=1, cutoff=0.6)), None)


def _did_you_mean(name: Any, valid: Iterable[Any]) -> str:
    hit = closest_name(name, [v for v in valid if isinstance(v, str)]) if isinstance(name, str) else None
    return f" (did you mean {hit!r}?)" if hit else ""


def _args_problem(errors: list[jsonschema.ValidationError]) -> tuple[jsonschema.ValidationError, str]:
    """The schema violation to report and its text. An unknown name comes first: a misspelt argument usually also
    shows up as a missing one, and the name is what has to be fixed."""
    e = next((x for x in errors if x.validator == "additionalProperties"), errors[0])
    if e.validator == "additionalProperties" and isinstance(e.instance, dict):
        known = e.schema.get("properties", {})
        free = [k for k in known if k not in e.instance]
        extra = [k for k in e.instance if k not in known]
        text = "unknown argument " + ", ".join(f"{k[:40]!r}{_did_you_mean(k, free)}" for k in extra[:3])
        missing = [k for k in e.schema.get("required", []) if k not in e.instance]
        return e, text + (f"; missing {', '.join(map(repr, missing))}" if missing else "")
    if e.validator == "enum":
        return e, e.message + _did_you_mean(e.instance, e.validator_value)
    return e, e.message


def validate_args(spec: ToolSpec, args: dict[str, Any]) -> ArgsCheck:
    """Stage ``args``: validate ``args`` against ``spec.args_schema`` with ``ARGS_FORMAT_CHECKER``.

    Raises ``ProtocolError(INVALID_ARGS, "args")`` for any schema violation other than a handle format (the
    message suggests the closest valid name for an unknown one and ends with the tool's arguments,
    :func:`args_usage`), then ``ProtocolError(UNKNOWN_HANDLE, "resolve")`` for a malformed handle.
    Returns the handle-typed values for the resolver.
    """
    v = _validator_for(spec.args_schema)
    hits: list[str] = []
    token = _HANDLE_HITS.set(hits)
    try:
        try:
            errors = sorted(v.iter_errors(args), key=lambda e: (list(map(str, e.absolute_path)), e.message))
        except RecursionError:
            raise ProtocolError(ErrorCode.INVALID_ARGS, "args", f"{spec.name}: args nested too deeply") from None
    finally:
        _HANDLE_HITS.reset(token)
    if errors:
        other = [e for e in errors if not _is_format_error(e)]
        if other:
            e, text = _args_problem(other)
            where = "/".join(str(p) for p in e.absolute_path) or "args"
            raise ProtocolError(ErrorCode.INVALID_ARGS, "args",
                                f"{spec.name}: {where}: {text}; arguments: {args_usage(spec)}")
        e = errors[0]
        where = "/".join(str(p) for p in e.absolute_path) or "args"
        bad = e.instance if isinstance(e.instance, str) else json.dumps(e.instance)[:40]
        raise ProtocolError(ErrorCode.UNKNOWN_HANDLE, "resolve",
                            f"{spec.name}: {where}: malformed handle {bad!r} (expected e.g. sel:1, r:3, ps:2/c:4)")
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h, None)
    return ArgsCheck(handles=tuple(seen))


# ----------------------------------------------------------------------------------------------------------------
# Stage 4: resolve


@dataclass(frozen=True)
class RenderInfo:
    """What the resolver needs about a render: its ``scene_rev`` and its mark aliases."""

    scene_rev: int
    marks: Mapping[int, Handle] = field(default_factory=dict)


@dataclass(frozen=True)
class ProposalInfo:
    """What the resolver needs about a proposal set: its ``scene_rev`` and (if known) its candidate numbers."""

    scene_rev: int
    candidates: Container[int] | None = None


@dataclass(frozen=True)
class PreviewInfo:
    """What the resolver needs about a preview: ``scene_rev`` at creation and ``created_at_obs``, the number ``n`` of
    the latest observation ``o:n`` when it was created (the observation announcing it is ``o:n+1``); None: no TTL
    (golden fixtures)."""

    scene_rev: int
    created_at_obs: int | None


@dataclass
class ResolveContext:
    """Snapshot of engine state used by :func:`resolve_action`. Built per action by the engine, or from a golden
    fixture's ``context`` by :meth:`from_golden`.

    Preview TTL: a preview made while ``o:k`` was the latest observation is usable while the
    latest observation is ``o:k+1 .. o:k+3`` (it expires once the model has seen 3 observations created after it).
    """

    track: str
    edit: bool
    scene_rev: int
    latest_observation: str
    specs: Mapping[str, ToolSpec]
    renders: Mapping[Handle, RenderInfo] = field(default_factory=dict)
    proposal_sets: Mapping[Handle, ProposalInfo] = field(default_factory=dict)
    persistent: Container[Handle] = field(default_factory=frozenset)
    previews: Mapping[Handle, PreviewInfo] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_golden(cls, ctx: dict[str, Any], specs: Mapping[str, ToolSpec]) -> "ResolveContext":
        """Build from a ``point_cloud_skill/testing/golden_cases`` ``context`` dict (see :mod:`point_cloud_skill.testing.golden`)."""
        renders = {Handle.parse(k): RenderInfo(v["scene_rev"], {int(a): Handle.parse(c) for a, c in
                                                                 v.get("marks", {}).items()})
                   for k, v in ctx.get("renders", {}).items()}
        proposals = {Handle.parse(k): ProposalInfo(v["scene_rev"]) for k, v in ctx.get("proposal_sets", {}).items()}
        previews = {Handle.parse(k): PreviewInfo(v["scene_rev"], None) for k, v in ctx.get("previews", {}).items()}
        return cls(track=ctx["track"], edit=bool(ctx["edit"]), scene_rev=ctx["scene_rev"],
                   latest_observation=ctx["latest_observation"], specs=specs, renders=renders,
                   proposal_sets=proposals, persistent=frozenset(Handle.parse(h) for h in ctx.get("handles", [])),
                   previews=previews)


def tool_enabled(spec: ToolSpec, track: str, edit: bool) -> bool:
    """Track and edit gating: ``track in spec.tracks``; destructive tools (``effects ==
    "destructive"`` or an ``edit.*`` name) also need the ``edit`` flag."""
    if track not in spec.tracks:
        return False
    needs_edit = spec.effects == "destructive" or spec.name.startswith("edit.")
    return edit or not needs_edit


def _suggest(name: str, candidates: Iterable[str]) -> list[str]:
    return difflib.get_close_matches(name, sorted(candidates), n=3, cutoff=0.5)


def check_tool(env: ActionEnvelope, ctx: ResolveContext) -> ToolSpec:
    """``UNKNOWN_TOOL`` / ``TOOL_NOT_IN_TRACK`` (stage ``resolve``). Returns the spec of an enabled tool."""
    spec = ctx.specs.get(env.tool)
    enabled = [n for n, s in ctx.specs.items() if tool_enabled(s, ctx.track, ctx.edit)]
    if spec is None:
        raise ProtocolError(ErrorCode.UNKNOWN_TOOL, "resolve", f"unknown tool {env.tool!r}",
                            suggested_tools=_suggest(env.tool, enabled))
    if not tool_enabled(spec, ctx.track, ctx.edit):
        why = "the edit flag is off" if ctx.track in spec.tracks else f"track {ctx.track} does not include it"
        raise ProtocolError(ErrorCode.TOOL_NOT_IN_TRACK, "resolve", f"{env.tool} is not enabled: {why}",
                            suggested_tools=[])
    return spec


def _unknown(msg: str) -> ProtocolError:
    return ProtocolError(ErrorCode.UNKNOWN_HANDLE, "resolve", msg, suggested_tools=[])


def resolve_handle(h: Handle, ctx: ResolveContext) -> None:
    """Existence and freshness of one handle. Raises ProtocolError (stage ``resolve``)."""
    if h.kind == "r":
        info = ctx.renders.get(h)
        if info is None:
            raise _unknown(f"unknown render {h}")
        if info.scene_rev != ctx.scene_rev:
            raise ProtocolError(ErrorCode.STALE_RENDER, "resolve",
                                f"{h} shows scene_rev {info.scene_rev}; current is {ctx.scene_rev}")
    elif h.kind == "ps":
        ps = h.parent or h
        pinfo = ctx.proposal_sets.get(ps)
        if pinfo is None:
            raise _unknown(f"unknown proposal set {ps}")
        if h.is_candidate and pinfo.candidates is not None and h.sub_n not in pinfo.candidates:
            raise _unknown(f"{ps} has no candidate c:{h.sub_n}")
        if pinfo.scene_rev != ctx.scene_rev:
            raise ProtocolError(ErrorCode.STALE_PROPOSAL, "resolve",
                                f"{ps} was made at scene_rev {pinfo.scene_rev}; current is {ctx.scene_rev}")
    elif h.kind in ("sel", "obj"):
        if h not in ctx.persistent:
            raise _unknown(f"unknown handle {h} (`pcs show S` lists the usable handles)")
    elif h.kind == "prev":
        vinfo = ctx.previews.get(h)
        if vinfo is None:
            raise _unknown(f"unknown preview {h}")
        if vinfo.scene_rev != ctx.scene_rev:
            raise ProtocolError(ErrorCode.STALE_STATE, "resolve",
                                f"{h} was made at scene_rev {vinfo.scene_rev}; current is {ctx.scene_rev}; "
                                f"previews do not survive geometry edits",
                                suggested_tools=["select.pick"])
        if vinfo.created_at_obs is not None and \
                Handle.parse(ctx.latest_observation).n > vinfo.created_at_obs + PREVIEW_TTL_OBSERVATIONS:
            raise _unknown(f"{h} expired {PREVIEW_TTL_OBSERVATIONS} observations after creation; save previews "
                           f"with select.save")
    elif h.kind == "o":
        latest = Handle.parse(ctx.latest_observation)
        if h.n > latest.n:
            raise _unknown(f"unknown observation {h}")


def resolve_marks(args: dict[str, Any], ctx: ResolveContext) -> list[Handle]:
    """Render-scoped mark aliases: ``args["render_id"]`` + ``args["marks"]`` -> candidate handles.

    Raises ``UNKNOWN_HANDLE`` for a mark the render does not show. Returns ``[]`` when the args have no marks.
    """
    marks = args.get("marks")
    rid = args.get("render_id")
    if not isinstance(marks, list) or not marks:
        return []
    if not isinstance(rid, str):
        raise _unknown("marks need the render_id of the image that shows them")
    try:
        rh = Handle.parse(rid)
    except HandleError as e:
        raise _unknown(str(e)) from None
    info = ctx.renders.get(rh)
    if info is None:
        raise _unknown(f"unknown render {rh}")
    out = []
    for m in marks:
        if not isinstance(m, int) or isinstance(m, bool) or m not in info.marks:
            raise _unknown(f"mark {m!r} is not shown in {rh}")
        out.append(info.marks[m])
    return out


_KIND_KEYS = {"render_id": ("r",)}


def resolve_action(env: ActionEnvelope, ctx: ResolveContext, check: ArgsCheck | None = None) -> list[Handle]:
    """Stage ``resolve`` after a successful ``args`` stage. Order: handle kinds of well-known keys, each handle (in
    schema order), then render-scoped marks (the tool and track are checked by :func:`validate_envelope`).

    Returns every resolved handle (including candidates resolved from marks). Raises :class:`ProtocolError`.
    """
    handles: list[Handle] = []
    for key, kinds in _KIND_KEYS.items():
        v = env.args.get(key)
        if isinstance(v, str):
            try:
                hk = Handle.parse(v)
            except HandleError as e:
                raise _unknown(str(e)) from None
            if hk.kind not in kinds:
                raise _unknown(f"{key} must be a {'/'.join(kinds)} handle, got {hk}")
    for s in (check.handles if check is not None else ()):
        try:
            h = Handle.parse(s)
        except HandleError as e:  # pragma: no cover  (format already checked)
            raise _unknown(str(e)) from None
        resolve_handle(h, ctx)
        handles.append(h)
    for c in resolve_marks(env.args, ctx):
        resolve_handle(c, ctx)
        handles.append(c)
    return handles


@dataclass(frozen=True)
class ValidatedAction:
    """An action that passed all four stages."""

    envelope: ActionEnvelope
    spec: ToolSpec
    handles: tuple[Handle, ...]
    notes: tuple[str, ...] = ()


def validate_action(raw: Any, ctx: ResolveContext) -> ValidatedAction:
    """All four stages on ``raw`` (text or dict). Raises :class:`ProtocolError` with the stage that failed.

    The tool lookup happens before ``args`` (a schema is needed) but its errors are ``resolve``-stage errors, so
    an args violation of a known tool still wins over a track or freshness error.
    """
    env = parse_action(raw)
    return validate_envelope(env, ctx)


def validate_envelope(env: ActionEnvelope, ctx: ResolveContext) -> ValidatedAction:
    """Stages ``args`` and ``resolve`` for an already-parsed envelope (see :func:`validate_action`)."""
    spec = ctx.specs.get(env.tool)
    check: ArgsCheck | None = None
    handle_error: ProtocolError | None = None
    if spec is not None:
        try:
            check = validate_args(spec, env.args)
        except ProtocolError as e:
            if e.stage == "args":
                raise
            handle_error = e  # malformed handle: a resolve-stage error, ranked after tool/track
    check_tool(env, ctx)
    if handle_error is not None:
        raise handle_error
    handles = resolve_action(env, ctx, check)
    return ValidatedAction(env, spec, tuple(handles), tuple(ctx.notes))  # type: ignore[arg-type]
