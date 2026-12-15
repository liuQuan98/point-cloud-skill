"""An isolated close-up of one membership is drawn in its true colours (no tint); several memberships stay tinted so
they can be told apart (the orange tint turned a brown-and-silver table "dark brown")."""

from __future__ import annotations

import numpy as np
from tl_helpers import GREEN, RED, World

from point_cloud_skill.runtime.task_inputs import GivenSelection
from point_cloud_skill.tools.candidate import TRUE_COLOURS


def _colour_error(w: World, rid: str, members: np.ndarray) -> float:
    """Mean absolute RGB difference between the close-up's pixels of ``members`` and those points' own colours."""
    img = w.png(rid, "highlight").astype(float)
    ids = w.render_buffers(rid)["ids"]
    hit = np.isin(ids, members)
    assert hit.sum() > 20
    want = np.asarray(w.store.state.rgb, float)[ids[hit]]
    return float(np.abs(img[hit] - want).mean())


def test_isolated_single_handle_true_colours_and_several_tinted(run_dir):
    w = World(run_dir, given=GivenSelection(RED, source="test proposal"))
    o = w.ok("candidate.inspect", {"handles": ["obj:1"], "mode": "isolated"})
    assert o.result["stats"]["obj:1"]["tint"] == TRUE_COLOURS
    assert _colour_error(w, o.result["render_id"], RED) < 2.0
    g = w.sel(GREEN, "g")
    o = w.ok("candidate.inspect", {"handles": ["obj:1", g], "mode": "isolated"})
    assert o.result["stats"]["obj:1"]["tint"] != TRUE_COLOURS
    assert _colour_error(w, o.result["render_id"], RED) > 10.0
    o = w.ok("candidate.inspect", {"handles": ["obj:1"]})          # context mode: still tinted
    assert o.result["stats"]["obj:1"]["tint"] != TRUE_COLOURS
