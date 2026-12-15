"""Playback reader for a run directory.

Playback only: it reads ``run.json``, ``events.jsonl`` and the render files. It never executes tools, never
commits commands and never constructs an engine. Consumers: ``pch replay`` and the GUI timeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from point_cloud_skill.contracts import Event, EventType, Observation, RenderRecord

#: Artifact kind of the composite first view.
COMPOSITE_KIND = "first_view_composite"


@dataclass(frozen=True)
class ImageFile:
    """One agent-visible image of an observation, resolved to a file."""

    observation_id: str
    index: int
    render_id: str
    variant: str
    path: Path


class RunReader:
    """Read-only view of ``outputs/runs/<run_id>/``. A truncated last line (crash mid-write) is ignored."""

    def __init__(self, run_dir: Path | str) -> None:
        self.root = Path(run_dir)
        if not (self.root / "events.jsonl").exists():
            raise FileNotFoundError(f"no events.jsonl in {self.root}")

    @property
    def manifest(self) -> dict[str, Any]:
        """``run.json`` (empty dict if missing)."""
        p = self.root / "run.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def events(self) -> Iterator[Event]:
        """Events in file (= ``seq``) order."""
        with open(self.root / "events.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # partial last line
                line = line.strip()
                if line:
                    yield Event.from_dict(json.loads(line))

    def events_of(self, *types: EventType | str) -> Iterator[Event]:
        """Events whose type is one of ``types``."""
        want = {EventType(t) for t in types}
        return (e for e in self.events() if e.type in want)

    def observations(self) -> Iterator[Observation]:
        """Every observation, in order (validated against the schema)."""
        for e in self.events_of(EventType.OBSERVATION):
            yield Observation.from_dict(e.payload)

    def renders(self) -> dict[str, RenderRecord]:
        """``{render_id: RenderRecord}`` from ``render`` events."""
        out = {}
        for e in self.events_of(EventType.RENDER):
            rec = RenderRecord.from_dict(e.payload["record"])
            out[str(rec.render_id)] = rec
        return out

    def image_path(self, render_id: str, variant: str) -> Path:
        """Absolute path of a render variant (raises KeyError if that variant was not written)."""
        rec = self.renders()[render_id]
        return self.root / rec.variants[variant]

    def composites(self) -> dict[str, Path]:
        """Composite first-view images by observation ID: the
        ``first_view_composite`` artifact written before ``o:0``. Empty for other runs."""
        out: dict[str, Path] = {}
        pending = None
        for e in self.events_of(EventType.ARTIFACT, EventType.OBSERVATION):
            if e.type == EventType.ARTIFACT and e.payload.get("kind") == COMPOSITE_KIND:
                pending = self.root / e.payload["path"]
            elif e.type == EventType.OBSERVATION and pending is not None:
                out[str(e.payload.get("observation_id"))] = pending
                pending = None
        return out

    def images(self) -> Iterator[ImageFile]:
        """Every agent-visible image, in observation order (for contact sheets and HTML timelines). A composite
        first view is listed with render ID and variant ``composite`` (it has no render of its own)."""
        renders = self.renders()
        comps = self.composites()
        for obs in self.observations():
            if str(obs.observation_id) in comps:
                yield ImageFile(str(obs.observation_id), 1, "composite", "composite", comps[str(obs.observation_id)])
            for im in obs.images:
                rec = renders.get(str(im.render_id))
                if rec is None or im.variant not in rec.variants:
                    continue
                yield ImageFile(str(obs.observation_id), im.index, str(im.render_id), im.variant,
                                self.root / rec.variants[im.variant])

    def outcome(self) -> dict[str, Any] | None:
        """Payload of the ``run_finished`` event, or None if the run did not finish."""
        last = None
        for e in self.events_of(EventType.RUN_FINISHED):
            last = e.payload
        return last
