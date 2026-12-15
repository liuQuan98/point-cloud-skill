"""Cross-check: the brute-force pick round trip on the real scene fixtures and store state.

The renderer tests themselves use local stand-ins (``tests/render/synth_scenes.py``).
"""

from __future__ import annotations

import pytest

from point_cloud_skill.render import cameras
from point_cloud_skill.scene import SceneStore, fixtures
from tests.render.test_render_roundtrip import _check_roundtrip

FIXTURES = ("boxes3", "table_chairs", "overlap", "sparse_lidar")


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("view", [("top", "ortho"), ("oblique", "perspective"), ("left", "ortho")])
@pytest.mark.parametrize("size_px", [1.0, 2.0, 3.0])
def test_roundtrip_on_scene_fixtures(name, view, size_px):
    state = SceneStore(fixtures.make(name), seed=0).state
    cam = cameras.preset(state, view[0], view[1], None, None)
    _check_roundtrip(state, cam, size_px, n_fg=300, n_bg=50)
