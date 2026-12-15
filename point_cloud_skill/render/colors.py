"""Per-point display colours for the render colour modes. Never label colours.

Deterministic; no randomness.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill.contracts import ErrorCode, ErrorInfo

#: Flat colour of ``neutral`` mode (and of ``rgb`` mode on a scene without RGB), uint8.
NEUTRAL_RGB: tuple[int, int, int] = (205, 205, 205)

# viridis anchors (matplotlib), 9 evenly spaced stops; linear interpolation in between
_VIRIDIS = np.array([
    [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141],
    [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]], dtype=np.float64)


class RenderPreconditionError(ValueError):
    """A render request the scene cannot satisfy (e.g. ``color_mode="intensity"`` on a scene without an
    intensity channel). ``error_info`` is the ready-made ``PRECONDITION_FAILED`` :class:`ErrorInfo`."""

    code = ErrorCode.PRECONDITION_FAILED

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.error_info = ErrorInfo(ErrorCode.PRECONDITION_FAILED, message, retryable=False)


def colormap(t: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] (clipped) to uint8[N,3] viridis colours."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0) * (len(_VIRIDIS) - 1)
    i = np.minimum(np.floor(t).astype(np.int64), len(_VIRIDIS) - 2)
    f = (t - i)[:, None]
    return np.round(_VIRIDIS[i] * (1 - f) + _VIRIDIS[i + 1] * f).astype(np.uint8)


def _normalise(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(ref, [2.0, 98.0]) if ref.size else (0.0, 1.0)
    if not hi > lo:
        return np.full(values.shape, 0.5)
    return (values - lo) / (hi - lo)


def point_colors(state: Any, ids: np.ndarray, mode: str) -> tuple[np.ndarray, str]:
    """Colours ``uint8[len(ids),3]`` for point IDs ``ids`` in colour ``mode``; returns ``(colours, mode_used)``.

    - ``rgb``: sensor colour ``state.rgb``; a scene without RGB falls back to ``neutral`` (and says so in
      ``mode_used``).
    - ``height``: world z mapped through viridis between the 2nd and 98th percentile of the active points' z.
    - ``intensity``: ``state.intensity`` (float[N], ruling 15.1) normalised the same way; a scene without
      intensity raises :class:`RenderPreconditionError` (``PRECONDITION_FAILED``; a ValueError subclass).
    - ``neutral``: flat :data:`NEUTRAL_RGB`.
    """
    ids = np.asarray(ids, dtype=np.int64)
    if mode == "rgb":
        if state.rgb is None:
            return point_colors(state, ids, "neutral")[0], "neutral"
        return np.asarray(state.rgb, dtype=np.uint8)[ids], "rgb"
    if mode == "neutral":
        return np.tile(np.array(NEUTRAL_RGB, dtype=np.uint8), (len(ids), 1)), "neutral"
    if mode == "height":
        z = np.asarray(state.xyz, dtype=np.float64)[:, 2]
        return colormap(_normalise(z[ids], z[np.asarray(state.active, dtype=bool)])), "height"
    if mode == "intensity":
        inten = getattr(state, "intensity", None)
        if inten is None:
            raise RenderPreconditionError("color_mode 'intensity' needs a scene with an intensity channel; "
                                          "this scene has none (use 'rgb', 'height' or 'neutral')")
        inten = np.asarray(inten, dtype=np.float64)
        return colormap(_normalise(inten[ids], inten[np.asarray(state.active, dtype=bool)])), "intensity"
    raise ValueError(f"unknown color_mode {mode!r}")
