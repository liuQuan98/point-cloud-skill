"""Real-data check: a scripted manual episode on S3DIS Area_5/office_19 through the engine with the tool registry:
view.preset top ortho -> candidate.propose fine -> candidate.inspect -> select.save -> measure.distance -> answer.final,
all producing PNGs; a re-run gives hash-equal marks and memberships. Skipped when the dataset is not available. Datasets
are read only; outputs go to ``run_dir``."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from point_cloud_skill.contracts import Handle
from point_cloud_skill.render import Renderer
from point_cloud_skill.runtime import Engine
from point_cloud_skill.scene import SceneStore
from point_cloud_skill.tools import ToolRegistry


def _episode(run_dir):
    from pcs_testdata import data_path

    from point_cloud_skill.data import load_scene

    try:
        scene = load_scene("s3dis", "Area_5/office_19", root=data_path("s3dis"))
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(f"S3DIS Area_5/office_19 not loadable: {e}")
    eng = Engine(SceneStore(scene, seed=0), Renderer(), ToolRegistry.default("T1", False), run_dir / "run",
                 track="T1", edit=False, run_id="office19-check", clock=lambda: 0.0)
    eng.initial_observation("office_19 probe")
    n = [0]

    def step(tool, args):
        n[0] += 1
        o = eng.execute({"protocol": "pch/1", "tool": tool, "args": args}, actor="script")
        assert o.status == "ok", (tool, o.error)
        return o

    st = eng.store.state
    act = st.xyz[st.active]
    lo, hi = act.min(0) - 0.1, act.max(0) + 0.1
    ceiling_cut = float(np.percentile(act[:, 2], 99.5)) - 0.35    # the probe's ceiling removal, as a crop
    step("view.crop", {"box": {"min": lo.tolist(), "max": [float(hi[0]), float(hi[1]), ceiling_cut]}})
    step("view.preset", {"preset": "top", "projection": "ortho"})
    o = step("candidate.propose", {"scale": "fine"})
    img = o.images[0]
    marks = {int(k): str(v) for k, v in img.marks.items()}
    assert img.variant == "marked" and len(marks) >= 6
    step("candidate.inspect", {"render_id": str(img.render_id), "marks": [1, 2]})
    step("select.save", {"source": marks[1], "name": "candidate 1", "label": "furniture", "confidence": 0.5})
    step("select.save", {"source": marks[2], "name": "candidate 2"})
    d = step("measure.distance", {"a": "obj:1", "b": "sel:1", "definition": "centroid"}).result["distance_m"]
    step("answer.final", {"answer": f"{d} m", "grounding": [{"handle": "obj:1", "role": "target"},
                                                           {"handle": "sel:1", "role": "reference"}],
                          "confidence": 0.5, "limitations": "scripted check"})
    run = eng.run_dir
    pngs = sorted(p.name for p in (run / "renders").glob("*.png"))
    e = eng.proposal_sets[Handle("ps", 1)]
    h = hashlib.sha256()
    for k in sorted(e.candidates):
        h.update(e.candidates[k].tobytes())
    grounding = [hashlib.sha256(np.load(p).tobytes()).hexdigest()
                 for p in sorted((run / "artifacts").glob("grounding_*.npy"))]
    ids = np.load(run / "renders" / f"r{img.render_id.n:04d}_ids.npz")["ids"]
    eng.close()
    return marks, h.hexdigest(), grounding, pngs, d, hashlib.sha256(ids.tobytes()).hexdigest()


def test_office19_episode_reproducible(run_dir):
    a = _episode(run_dir / "a")
    b = _episode(run_dir / "b")
    marks, _, grounding, pngs, _, _ = a
    assert len(grounding) == 2 and any(p.endswith("_marked.png") for p in pngs)
    assert any(p.endswith("_highlight.png") for p in pngs)
    assert a == b
