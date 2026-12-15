"""Step cards of a recorded session, built from its ``events.jsonl``: one :class:`StepCard` per action, with its
tool, arguments, memo, status, result, created handles and the images the agent was shown. The GIF builds its
captions from these cards (:mod:`point_cloud_skill.gif.narrate`).

Events are read as plain dicts and only the fields used here are looked at, so a log written by a newer engine (extra
fields, extra event types) still reads. :meth:`RunModel.apply` consumes one event at a time, in file order.

Cards are keyed by the event's ``action_id`` (an action without one gets ``#<seq>``). The initial view before ``o:0``
is card ``o:0``; events without an ``action_id`` attach to the open card; an observation with no open card gets its
own card.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


# ------------------------------------------------------------------------------------------------ records

@dataclass
class CardImage:
    """One agent-visible image of a card: render ID (``composite`` for the first-view overview), variant and the
    PNG path relative to the session folder, as recorded (the file may have been deleted since)."""

    render_id: str
    variant: str
    path: str | None


@dataclass
class StepCard:
    """One action.

    ``status``: ``proposed`` -> ``running`` -> ``ok`` | ``empty`` | ``error``; ``rejected`` (validation failed);
    ``not_run`` (a batch action that was not run). ``images`` are the observation's agent-visible images, ``renders``
    every render the action produced."""

    key: str
    actor: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    memo: str | None = None
    status: str = "proposed"
    error_code: str | None = None
    error_message: str | None = None
    created: list[str] = field(default_factory=list)
    renders: list[str] = field(default_factory=list)
    images: list[CardImage] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    observation_id: str | None = None
    scene_rev: int | None = None
    state_changed: bool = False
    result: dict[str, Any] | None = None
    first_seq: int = 0
    #: Action batches: the batch id, this action's 1-based place and the batch length (None for a single action);
    #: ``reason`` of a ``not_run`` action.
    batch_id: str | None = None
    batch_index: int | None = None
    batch_len: int | None = None
    reason: str | None = None
    #: Renders of this action that were not attached to the observation (never seen by the agent).
    not_shown: list[str] = field(default_factory=list)

    @property
    def obs_index(self) -> int | None:
        """``n`` of the card's observation ``o:n`` (None before its observation was recorded)."""
        kind, _, n = str(self.observation_id).partition(":")
        return int(n) if kind == "o" and n.isdigit() else None

    def sentence(self, info: dict[str, Any] | None = None, run_over: bool = False) -> str:
        """The plain-English one-liner of this card (:func:`point_cloud_skill.gif.narrate.describe_card`)."""
        from point_cloud_skill.gif.narrate import describe_card

        return describe_card(self, info, run_over)


#: Non-ASCII characters seen in caption text (narrate templates, outcome text, the agent's own text) -> ASCII.
ASCII_MAP: dict[str, str] = {
    "—": "-", "–": "-", "‒": "-", "‑": "-", "‐": "-", "−": "-", "―": "-",
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
    "…": "...", "×": "x", "°": " deg", "→": "->", "←": "<-", "↔": "<->",
    "⇒": "=>", "≤": "<=", "≥": ">=", "≠": "!=", "≈": "~", "±": "+/-",
    "·": ".", "•": "*", "µ": "u", "μ": "u", "²": "^2", "³": "^3", " ": " ",
    " ": " ", " ": " ", " ": " ", " ": " ", "​": "", "﻿": "", "✓": "v",
    "✗": "x", "©": "(c)", "®": "(R)", "™": "(TM)", "½": "1/2", "¼": "1/4",
    "¾": "3/4", "∞": "inf", "Δ": "delta", "α": "alpha", "θ": "theta",
}
_ASCII_TABLE = str.maketrans(ASCII_MAP)


def ascii_text(text: Any) -> str:
    """``text`` as pure ASCII (the caption font has no glyph for most other characters): typographic dashes,
    quotes, ellipsis, ``x``, degrees, arrows etc. via :data:`ASCII_MAP`; accented letters lose their accent (NFKD);
    tabs become spaces; any other non-ASCII character becomes ``?``. Newlines are kept."""
    s = str(text).translate(_ASCII_TABLE).replace("\t", "    ")
    if s.isascii():
        return s
    out = []
    for ch in s:
        if ch.isascii():
            out.append(ch)
            continue
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        out.append(base if base and base.isascii() else "?")
    return "".join(out)


# ------------------------------------------------------------------------------------------------ reading

def read_events(session_dir: str | Path) -> Iterator[dict[str, Any]]:
    """The events of ``session_dir/events.jsonl`` as dicts, in file order. A partial last line (a crash mid-write)
    and lines that are not JSON objects are skipped."""
    with open(Path(session_dir) / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict):
                yield ev


def read_manifest(session_dir: str | Path) -> dict[str, Any]:
    """``session_dir/run.json`` ({} when missing or unreadable)."""
    try:
        d = json.loads((Path(session_dir) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _envelope(raw: Any) -> dict[str, Any] | None:
    """The action object of an ``action_proposed`` raw value (a dict, or its JSON text), else None."""
    if isinstance(raw, dict):
        return raw
    try:
        d = json.loads(str(raw))
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


# ------------------------------------------------------------------------------------------------ model

class RunModel:
    """Cards and context of a recorded session (see the module docstring).

    Public state: ``cards`` (key -> :class:`StepCard`, in order), ``renders`` (render_id -> ``{"record": dict,
    "paths": dict}``), ``first_view`` (``{"path", "primary", "tiles"}`` once ``o:0`` carried a composite overview),
    ``handle_info`` (handle -> name, label, point counts, source), ``ego`` (observer pose), ``given`` (the task's
    given object), ``task_text``/``question_text``, ``scene_id``, ``outcome`` (the ``run_finished`` payload or
    None).
    """

    def __init__(self, *, question: str | None = None, ego: dict[str, Any] | None = None) -> None:
        """``question`` / ``ego``: what ``run.json`` recorded; the events override them when they carry their own."""
        self.cards: dict[str, StepCard] = {}
        self.renders: dict[str, dict[str, Any]] = {}
        self.first_view: dict[str, Any] | None = None
        self.handle_info: dict[str, dict[str, Any]] = {}
        self.ego: dict[str, Any] | None = dict(ego) if isinstance(ego, dict) and ego.get("position") else None
        self.given: dict[str, Any] | None = None
        self.task_text: str | None = None
        self.question_text: str | None = str(question) if question else None
        self.scene_id: str | None = None
        self.outcome: dict[str, Any] | None = None
        self._seq = -1
        self._open: str | None = None
        self._batch_keys: list[str] = []
        self._composite_path: str | None = None

    @property
    def finished(self) -> bool:
        """True once ``run_finished`` was seen."""
        return self.outcome is not None

    def card_list(self) -> list[StepCard]:
        """Cards in order."""
        return list(self.cards.values())

    def apply_all(self, events: Iterable[dict[str, Any]]) -> "RunModel":
        """Apply events in order; returns self."""
        for ev in events:
            self.apply(ev)
        return self

    def apply(self, ev: dict[str, Any]) -> None:
        """Consume one event dict. Unknown event types are ignored."""
        seq = ev.get("seq")
        self._seq = int(seq) if isinstance(seq, int) else self._seq + 1
        p = ev.get("payload")
        p = p if isinstance(p, dict) else {}
        handler = getattr(self, f"_on_{ev.get('type')}", None)
        if handler is not None:
            handler(ev.get("action_id"), p)

    # ------------------------------------------------------------------------------------------ helpers
    def _card(self, key: str) -> StepCard:
        c = self.cards.get(key)
        if c is None:
            c = self.cards[key] = StepCard(key=key, first_seq=self._seq)
        return c

    def _target(self, action_id: str | None) -> StepCard | None:
        """The card an event belongs to: the open card when it matches, else by ``action_id``, else the initial
        ``o:0`` card before the first observation."""
        if self._open is not None and (action_id is None or self._open.split("#")[0] == action_id):
            return self.cards[self._open]
        if action_id is not None:
            return self.cards.get(action_id)
        if not any(c.observation_id for c in self.cards.values()):
            c = self._card("o:0")
            if c.tool is None:
                c.actor, c.tool, c.status = "script", "initial view", "running"
            return c
        return None

    # ------------------------------------------------------------------------------------------ handlers
    def _on_run_started(self, action_id: str | None, p: dict[str, Any]) -> None:
        self.scene_id = p.get("scene_id") or self.scene_id
        if p.get("question"):
            self.question_text = str(p["question"])
        if p.get("task"):
            self.task_text = str(p["task"])

    def _on_action_proposed(self, action_id: str | None, p: dict[str, Any]) -> None:
        key = str(action_id) if action_id is not None else f"#{self._seq}"
        if key in self.cards:   # a repeated action id: keep cards distinct
            key = f"{key}#{self._seq}"
        c = self._card(key)
        env = _envelope(p.get("raw")) or {}
        c.actor = p.get("actor")
        c.tool = p.get("tool") or env.get("tool")
        if isinstance(env.get("args"), dict):
            c.args = env["args"]
        if env.get("memo"):
            c.memo = str(env["memo"])
        n = p.get("batch_len")
        if isinstance(n, int) and n > 1:
            c.batch_id, c.batch_index, c.batch_len = p.get("batch_id"), p.get("batch_index"), n
            if c.batch_index == 1:
                self._batch_keys = []
            self._batch_keys.append(key)
        self._open = key

    def _on_action_rejected(self, action_id: str | None, p: dict[str, Any]) -> None:
        c = self._target(action_id)
        if c is not None:
            c.status = "rejected"
            c.error_code, c.error_message = p.get("code"), p.get("message")

    def _on_action_started(self, action_id: str | None, p: dict[str, Any]) -> None:
        c = self._target(action_id)
        if c is not None:
            c.status = "running"
            c.tool = p.get("tool") or c.tool
            c.args = p.get("args") if isinstance(p.get("args"), dict) else c.args
            c.actor = p.get("actor") or c.actor

    def _on_action_completed(self, action_id: str | None, p: dict[str, Any]) -> None:
        c = self._target(action_id)
        if c is None:
            return
        if c.status != "rejected":
            c.status = p.get("status") or c.status
        c.error_code = p.get("error_code") or c.error_code
        c.created = [str(h) for h in p.get("created") or []]
        for r in p.get("renders") or []:
            if str(r) not in c.renders:
                c.renders.append(str(r))
        c.state_changed = bool(p.get("state_changed"))
        c.scene_rev = p.get("scene_rev")
        if p.get("status") == "not_run":
            c.reason = p.get("reason")

    def _image(self, im: dict[str, Any]) -> CardImage:
        rid, variant = str(im.get("render_id")), str(im.get("variant"))
        rec = self.renders.get(rid) or {}
        path = (rec.get("paths") or {}).get(variant) or ((rec.get("record") or {}).get("variants") or {}).get(variant)
        return CardImage(rid, variant, path)

    def _on_batch_observation(self, p: dict[str, Any]) -> None:
        """An observation answering a batch: each action's card gets its own entry (status, result, error or
        not-run reason) and each image goes to the card whose action rendered it."""
        entries = [e for e in p.get("batch") or [] if isinstance(e, dict)]
        cards = [self.cards[k] for k in self._batch_keys if k in self.cards][-len(entries):] if entries else []
        for c, e in zip(cards, entries):
            c.observation_id = p.get("observation_id")
            st = e.get("status")
            if st == "not_run":
                c.status, c.reason = "not_run", e.get("reason") or c.reason
                c.error_code = e.get("code") or c.error_code
            elif st == "error":
                err = e.get("error") or {}
                c.error_code = c.error_code or err.get("code")
                c.error_message = err.get("message")
                if c.status != "rejected":
                    c.status = "error"
            elif c.status in ("running", "proposed"):
                c.status = st or c.status
            if e.get("not_shown"):
                c.not_shown = [str(x) for x in e["not_shown"]]
            if isinstance(e.get("result"), dict) and e["result"]:
                c.result = dict(e["result"])
                self._note_ego(e["result"])
            self._learn_handles(c, {**p, "error": e.get("error")})
            c.scene_rev = p.get("scene_rev", c.scene_rev)
        for im in p.get("images") or []:
            if not isinstance(im, dict):
                continue
            rid = str(im.get("render_id"))
            owner = next((c for c in cards if rid in c.renders), cards[-1] if cards else None)
            if owner is not None:
                owner.images.append(self._image(im))
        last = next((c for c in reversed(cards) if c.status != "not_run"), cards[-1] if cards else None)
        for w in p.get("warnings") or []:
            code = w.get("code") if isinstance(w, dict) else str(w)
            if last is not None and code not in last.warnings:
                last.warnings.append(code)
        self._open = None
        self._batch_keys = []

    def _note_ego(self, result: dict[str, Any]) -> None:
        """A ``view.ego`` result names the pose and the exact eye point it used."""
        ego = result.get("ego")
        if not isinstance(ego, dict) or not isinstance(ego.get("pose"), dict):
            return
        pose = ego["pose"]
        cur = dict(self.ego or {})
        cur.update({"position": list(pose.get("position") or cur.get("position") or []),
                    "yaw_deg": pose.get("yaw_deg", cur.get("yaw_deg"))})
        if isinstance(ego.get("eye"), list) and len(ego["eye"]) == 3:
            cur["eye"] = [float(v) for v in ego["eye"]]
        self.ego = cur

    def _on_observation(self, action_id: str | None, p: dict[str, Any]) -> None:
        if p.get("batch"):
            self._on_batch_observation(p)
            return
        c = self._target(action_id)
        if c is None:
            c = self._card(str(p.get("observation_id") or f"#{self._seq}"))
            c.actor, c.tool, c.status = "engine", "unsolicited observation", p.get("status", "ok")
        c.observation_id = p.get("observation_id")
        res = p.get("result") if isinstance(p.get("result"), dict) else {}
        c.result = dict(res) or c.result
        self._note_ego(res)
        given = res.get("given")
        if isinstance(given, dict) and given.get("handle"):
            self.given = {k: given.get(k) for k in ("handle", "label", "n_points")}
        self._learn_handles(c, p)
        if c.status in ("running", "proposed"):
            c.status = p.get("status", c.status)
        err = p.get("error")
        if isinstance(err, dict) and err:
            c.error_code = c.error_code or err.get("code")
            c.error_message = err.get("message")
            if c.status != "rejected":
                c.status = "error"
        c.images = []
        fv = res.get("first_view")
        if self._composite_path is not None and isinstance(fv, dict):  # composite first view
            tiles = [t for t in fv.get("tiles") or [] if isinstance(t, dict)]
            ids = [str(t.get("render_id")) for t in tiles]
            primary = next((str(t.get("render_id")) for t in tiles if t.get("view") == 1), ids[0] if ids else None)
            self.first_view = {"path": self._composite_path, "primary": primary, "tiles": tiles}
            c.images.append(CardImage("composite", "composite", self._composite_path))
        self._composite_path = None
        for im in p.get("images") or []:
            if isinstance(im, dict):
                c.images.append(self._image(im))
        for w in p.get("warnings") or []:
            code = w.get("code") if isinstance(w, dict) else str(w)
            if code not in c.warnings:
                c.warnings.append(code)
        c.scene_rev = p.get("scene_rev", c.scene_rev)
        self._open = None

    def _learn_handles(self, c: StepCard, p: dict[str, Any]) -> None:
        """Update :attr:`handle_info` (names, labels, counts, sources) from an observation's ledger and from
        ``select.save`` / ``answer.final`` results, so captions can name objects."""
        led = (p.get("ledger") or {}).get("handles") if isinstance(p.get("ledger"), dict) else None
        if isinstance(led, dict):
            for h, e in led.items():
                if isinstance(e, dict):
                    info = self.handle_info.setdefault(str(h), {})
                    info.update({k: e.get(k) for k in ("name", "n_active", "n_total", "valid") if k in e})
        res = c.result or {}
        if c.tool == "select.save" and c.created and not p.get("error"):
            a = c.args or {}
            info = self.handle_info.setdefault(c.created[0], {})
            info.update({"name": a.get("name"), "label": a.get("label"), "source": a.get("source")})
            for k in ("n_active", "n_total"):
                if res.get(k) is not None:
                    info[k] = res[k]
        if c.tool == "answer.final":
            for g in res.get("resolved_grounding") or []:
                if isinstance(g, dict) and g.get("source"):
                    self.handle_info.setdefault(str(g.get("handle")), {})["source"] = g["source"]

    def _on_render(self, action_id: str | None, p: dict[str, Any]) -> None:
        rec = p.get("record") if isinstance(p.get("record"), dict) else {}
        rid = str(rec.get("render_id"))
        # the first record of a render id is the one the agent saw; a later event for the same id (a re-render of
        # the same recipe) never replaces it
        self.renders.setdefault(rid, {"record": rec, "paths": dict(p.get("paths") or {})})
        c = self._target(action_id)
        if c is not None and rid not in c.renders:
            c.renders.append(rid)

    def _on_artifact(self, action_id: str | None, p: dict[str, Any]) -> None:
        if p.get("kind") == "first_view_composite":  # attached to the next observation (o:0)
            self._composite_path = str(p.get("path"))

    def _on_warning(self, action_id: str | None, p: dict[str, Any]) -> None:
        code = str(p.get("code"))
        c = self._target(action_id)
        if c is not None and code not in c.warnings:
            c.warnings.append(code)

    def _on_run_finished(self, action_id: str | None, p: dict[str, Any]) -> None:
        self.outcome = dict(p)
        self._open = None


__all__ = ["ASCII_MAP", "CardImage", "RunModel", "StepCard", "ascii_text", "read_events", "read_manifest"]
