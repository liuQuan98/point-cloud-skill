"""Render records.

The renderer produces records, the runtime assigns ``render_id`` and persists them, the overlays fill marks and
highlights. A record is the immutable description of one render: enough to show the exact image or reproduce the
camera. ``variants`` maps a variant name to a path relative to the run directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from point_cloud_skill.contracts._util import check_keys, is_int, literal, vec
from point_cloud_skill.contracts.geometry import Box, Camera, CutawaySpec
from point_cloud_skill.contracts.ids import Handle

ColorMode = Literal["rgb", "height", "intensity", "neutral"]
COLOR_MODES: tuple[str, ...] = ("rgb", "height", "intensity", "neutral")


def _set(obj: object, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


@dataclass(frozen=True)
class RenderRecord:
    """Immutable record of one render.

    - ``scene_rev``: scene revision the render shows; picks against another revision are ``STALE_RENDER``.
    - ``point_size_px``: square splat size in pixels. ``background``: RGB floats in [0, 1].
    - ``color_mode``: never label colours.
    - ``marks``: mark alias (int, scoped to this render) -> candidate handle ``ps:n/c:k``.
    - ``highlight``: selection/candidate handles tinted in this image.
    - ``variants``: e.g. ``{"clean": "renders/r0017_clean.png", "ids": "renders/r0017_ids.npz"}``.
    - ``isolated``: True for an isolated-mode render (only the highlighted members drawn).
      Wire key ``isolated``; a missing key reads as False (old run dirs).
    - ``png_sha256``: variant -> sha256 (hex) of the PNG file the engine wrote for it (e.g. ``{"clean": "ab12..."}``),
      so a host can tell its own files from others and check a regenerated image. Omitted from the wire form when
      empty (a record not written by the engine).
    """

    render_id: Handle | None
    scene_rev: int
    camera: Camera
    point_size_px: float
    background: tuple[float, ...]
    color_mode: ColorMode
    crop: Box | None = None
    cutaway: CutawaySpec | None = None
    hidden_note: str | None = None
    marks: dict[int, Handle] = field(default_factory=dict)
    proposal_set: Handle | None = None
    highlight: list[Handle] = field(default_factory=list)
    variants: dict[str, str] = field(default_factory=dict)
    backend: str | None = None
    isolated: bool = False
    png_sha256: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.render_id is not None and (not isinstance(self.render_id, Handle) or self.render_id.kind != "r"):
            raise ValueError(f"render_id must be an r:n Handle or None, got {self.render_id!r}")
        if not is_int(self.scene_rev) or self.scene_rev < 0:
            raise ValueError(f"scene_rev must be an int >= 0, got {self.scene_rev!r}")
        _set(self, "scene_rev", int(self.scene_rev))
        if not isinstance(self.camera, Camera):
            raise ValueError("camera must be a Camera")
        _set(self, "point_size_px", float(self.point_size_px))
        _set(self, "background", vec(self.background, len(tuple(self.background)), "background"))
        literal(self.color_mode, COLOR_MODES, "RenderRecord.color_mode")
        for alias, h in self.marks.items():
            if not is_int(alias) or not isinstance(h, Handle) or not h.is_candidate:
                raise ValueError(f"marks must map int -> candidate Handle, got {alias!r}: {h!r}")
        if self.proposal_set is not None and (self.proposal_set.kind != "ps" or self.proposal_set.is_candidate):
            raise ValueError(f"proposal_set must be a ps:n Handle, got {self.proposal_set}")
        if not all(isinstance(h, Handle) for h in self.highlight):
            raise ValueError("highlight must be a list of Handles")
        if not isinstance(self.isolated, bool):
            raise ValueError(f"isolated must be a bool, got {self.isolated!r}")
        _set(self, "isolated", bool(self.isolated))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (``render`` event payload core, ``run_dir`` persistence)."""
        d: dict[str, Any] = {
            "render_id": None if self.render_id is None else str(self.render_id),
            "scene_rev": self.scene_rev,
            "camera": self.camera.to_dict(),
            "point_size_px": self.point_size_px,
            "background": list(self.background),
            "color_mode": self.color_mode,
            "crop": None if self.crop is None else self.crop.to_dict(),
            "cutaway": None if self.cutaway is None else self.cutaway.to_dict(),
            "hidden_note": self.hidden_note,
            "marks": {str(k): str(v) for k, v in sorted(self.marks.items())},
            "proposal_set": None if self.proposal_set is None else str(self.proposal_set),
            "highlight": [str(h) for h in self.highlight],
            "variants": dict(self.variants),
            "isolated": self.isolated,
        }
        if self.backend is not None:
            d["backend"] = self.backend
        if self.png_sha256:
            d["png_sha256"] = dict(sorted(self.png_sha256.items()))
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RenderRecord":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("scene_rev", "camera", "point_size_px", "background", "color_mode"),
                   ("render_id", "crop", "cutaway", "hidden_note", "marks", "proposal_set", "highlight", "variants",
                    "backend", "isolated", "png_sha256"), "RenderRecord")
        d = dict(d)
        raw_rid = d.pop("render_id", None)
        return cls(
            render_id=None if raw_rid is None else Handle.parse(raw_rid),
            scene_rev=d.pop("scene_rev"),
            camera=Camera.from_dict(d.pop("camera")),
            point_size_px=d.pop("point_size_px"),
            background=tuple(d.pop("background")),
            color_mode=d.pop("color_mode"),
            crop=None if d.get("crop") is None else Box.from_dict(d["crop"]),
            cutaway=None if d.get("cutaway") is None else CutawaySpec.from_dict(d["cutaway"]),
            hidden_note=d.get("hidden_note"),
            marks={int(k): Handle.parse(v) for k, v in d.get("marks", {}).items()},
            proposal_set=None if d.get("proposal_set") is None else Handle.parse(d["proposal_set"]),
            highlight=[Handle.parse(h) for h in d.get("highlight", [])],
            variants=dict(d.get("variants", {})),
            backend=d.get("backend"),
            isolated=bool(d.get("isolated", False)),
            png_sha256=dict(d.get("png_sha256", {})),
        )
