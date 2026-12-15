"""Loader and format definition for the golden ``pch/1`` fixtures in ``point_cloud_skill/testing/golden_cases/``.

Consumers: the runtime parser/validator tests, the prompt's worked examples and ``pch manual --actions``.

Each fixture is one JSON file whose ``name`` equals its file stem. Common keys: ``name``, ``kind``,
``description``, ``source`` (doc reference). Kinds:

``action``
    ``raw``: the exact text the actor sent (may contain fences, prose or several objects).
    ``context``: state needed to evaluate it (see below).
    ``expect``: ``{"ok": true, "envelope": {...}}`` (the parsed envelope dict) or
    ``{"ok": false, "stage": <stage>, "error_code": <ErrorCode>}``.

``episode``
    ``steps``: list of ``{"observation_text", "action_raw", "context", "expect"}``. ``observation_text`` is the
    (abbreviated) observation shown before the action, verbatim from the prompt's worked examples; ``action_raw`` is the
    action verbatim. ``expect`` is as for ``action``.

``batch``
    ``raw``: a whole reply that may hold several action objects; ``max_batch``: the run's limit; ``context`` as for
    ``action``; ``expect``: ``{"ok": true, "envelopes": [...]}`` (the parsed envelopes in order, from
    :func:`point_cloud_skill.runtime.protocol.parse_reply`) or ``{"ok": false, "stage": "text"|"envelope", "error_code": ...}``
    (a whole-reply rejection: nothing runs). Execution-level outcomes (``not_run``, ``FINAL_IN_BATCH``, duplicates)
    are the engine's and are described in ``description``.

``observation``
    ``observation``: a full observation dict. ``expect``: ``{"ok": true}`` or
    ``{"ok": false, "error_code": "INVALID_ENVELOPE"}`` (schema violation).

Stages, in evaluation order (first failing stage wins): ``text`` (one JSON object out of the raw text: INVALID_JSON,
MULTIPLE_ACTIONS, PROSE_OUTSIDE_JSON), ``envelope`` (``ACTION_SCHEMA``; violations are INVALID_ENVELOPE), ``args``
(tool ``args_schema``: INVALID_ARGS), ``resolve`` (UNKNOWN_TOOL, TOOL_NOT_IN_TRACK, UNKNOWN_HANDLE, STALE_*).

``context`` keys: ``track`` (T0/T1/T2), ``edit`` (bool), ``scene_rev`` (current revision), ``latest_observation``
(``o:n``), ``renders`` (``{"r:n": {"scene_rev": int, "marks": {"1": "ps:n/c:k"}}}``), ``proposal_sets``
(``{"ps:n": {"scene_rev": int}}``), ``handles`` (valid persistent ``sel``/``obj`` handles), ``previews``
(``{"prev:n": {"scene_rev": int, "created_after_action": "a:n"}}``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GOLDEN_DIR = Path(__file__).resolve().parent / "golden_cases"   # package data: the runtime prompt (section H) is built from these
KINDS = ("action", "episode", "observation", "batch")
STAGES = ("text", "envelope", "args", "resolve")


def load_golden(kind: str | None = None, directory: Path | None = None) -> list[dict[str, Any]]:
    """Return all golden fixtures (optionally of one ``kind``), sorted by name. Read-only; never writes."""
    d = Path(directory) if directory is not None else GOLDEN_DIR
    cases = []
    for p in sorted(d.glob("*.json")):
        case = json.loads(p.read_text(encoding="utf-8"))
        case["_path"] = str(p)
        if kind is None or case.get("kind") == kind:
            cases.append(case)
    return cases


def golden_actions_jsonl(directory: Path | None = None) -> list[str]:
    """Raw texts of every action expected to parse OK (single fixtures, then episode steps), for manual-mode
    smoke runs. Fenced actions are included as-is."""
    out = [c["raw"] for c in load_golden("action", directory) if c["expect"]["ok"]]
    for ep in load_golden("episode", directory):
        out += [s["action_raw"] for s in ep["steps"] if s["expect"]["ok"]]
    return out
