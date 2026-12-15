"""Golden-image tests (with tolerance) for overlays on fixtures: marks, tint, scale bar, axis glyph, cutaway.

Regenerate after an intentional visual change with ``PCH_REGEN_GOLDEN=1 pytest tests/render/test_overlays_golden.py``
and look at the PNGs in ``tests/render/golden_overlays/`` before committing them.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from point_cloud_skill.contracts import Handle
from point_cloud_skill.render import Renderer, RenderOpts, cameras
from point_cloud_skill.render.overlays import OverlaySpec, compose
from point_cloud_skill.scene import SceneStore, fixtures
from tests.render.test_overlays import CHAIRS, TABLE, _dense_scene, _Planes, _tc_marks

GOLDEN = Path(__file__).parent / "golden_overlays"
REGEN = os.environ.get("PCH_REGEN_GOLDEN") == "1"


def _tc():
    return SceneStore(fixtures.make("table_chairs"), seed=0).state


def _case(name):
    if name == "tc_top_marks":
        st = _tc()
        cam = cameras.preset(st, "top", "ortho")
        return st, cam, OverlaySpec(marks=_tc_marks()), "marked"
    if name == "tc_oblique_tint":
        st = _tc()
        cam = cameras.preset(st, "oblique", "perspective")
        return st, cam, OverlaySpec(highlights=[TABLE, CHAIRS[0], CHAIRS[2]]), "clean"
    if name == "tc_oblique_cutaway_marks":
        st = _tc()
        cam = cameras.preset(st, "oblique", "perspective")
        return st, cam, OverlaySpec(marks=_tc_marks(), cutaway="auto", planes=_Planes(np.asarray(st.xyz)),
                                    planes_handle=Handle("ps", 2), mark_outline=True), "marked"
    if name == "dense20_marks":
        st, members = _dense_scene()
        cam = cameras.preset(st, "top", "ortho")
        return st, cam, OverlaySpec(marks={i + 1: m for i, m in enumerate(members)}, max_marks=20), "marked"
    raise KeyError(name)


@pytest.mark.parametrize("name", ["tc_top_marks", "tc_oblique_tint", "tc_oblique_cutaway_marks", "dense20_marks"])
def test_golden(name):
    st, cam, spec, variant = _case(name)
    rec, im = Renderer().render(st, cam, RenderOpts())
    img = compose(im["rgb"], rec, im["ids"], im["depth"], st, spec)[variant]
    path = GOLDEN / f"{name}.png"
    if REGEN:
        GOLDEN.mkdir(exist_ok=True)
        Image.fromarray(img).save(path)
    assert path.exists(), f"missing golden {path}; run with PCH_REGEN_GOLDEN=1 and inspect it"
    ref = np.asarray(Image.open(path).convert("RGB"))
    assert ref.shape == img.shape
    diff = np.abs(ref.astype(np.int16) - img.astype(np.int16)).max(axis=2)
    assert (diff > 16).mean() <= 0.005, f"{name}: {(diff > 16).mean():.4f} of pixels differ"
    assert diff.mean() < 0.5
