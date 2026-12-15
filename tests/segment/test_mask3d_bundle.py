"""Bundle proposals as the Mask3D source: the torch-free reader (refuses globals), the MaskSet mapping (row =
proposal id, no scores), ``candidate.propose scale:"mask3d"`` on it (no scores shown; labels absent in the masks-only
condition), the fallback, and a real benchmark bundle when it is readable."""

from __future__ import annotations

import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from point_cloud_skill.segment.mask3d import Mask3DError
from point_cloud_skill.segment.mask3d_bundle import (
    BUNDLE_CHECKPOINT,
    bundle_maskset,
    load_bundle_source,
    proposal_ids,
    read_bundle_proposals,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tl_helpers import BLUE, GREEN, RED, World, scene  # noqa: E402



def _proposals_root() -> Path | None:
    """The Scan2Cap Mask3D proposal folder (``PCS_TEST_DATA_CONFIG`` key ``scan2cap``/mask3d_inst_seg), if set."""
    from pcs_testdata import data_path

    r = data_path("scan2cap")
    return None if r is None else Path(r) / "mask3d_inst_seg"


PROPOSALS = _proposals_root()


def write_pt(path: Path, obj, payload: bytes | None = None) -> Path:
    """A file in torch.save's zip layout (``<stem>/data.pkl``) holding plain Python objects."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{path.stem}/data.pkl", payload if payload is not None else pickle.dumps(obj, protocol=2))
        zf.writestr(f"{path.stem}/version", "3\n")
    path.write_bytes(buf.getvalue())
    return path


PROPS = [{"label": "box", "segments": [int(i) for i in GREEN]},
         {"label": "box", "segments": [int(i) for i in RED[::-1]]},
         {"label": "floor", "segments": []},
         {"label": "crate", "segments": [int(i) for i in BLUE]}]


def test_reader_and_maskset(run_dir):
    p = write_pt(run_dir / "scene_x.pt", PROPS)
    props = read_bundle_proposals(p)
    assert len(props) == 4 and np.array_equal(proposal_ids(props, 1), RED)
    with pytest.raises(IndexError):
        proposal_ids(props, 4)
    ms = bundle_maskset(props, n_points=7500, geometry_fingerprint="f" * 64, scene_id="s")
    assert ms.n_masks == 4 and ms.checkpoint_id == BUNDLE_CHECKPOINT and ms.meta["scores_known"] is False
    assert np.array_equal(ms.mask(1), RED) and ms.mask(2).size == 0       # row = proposal id
    assert ms.label_name(3) == "crate"
    with pytest.raises(Mask3DError):
        bundle_maskset(props, n_points=5000, geometry_fingerprint="f" * 64)   # IDs out of range


def test_reader_refuses_globals_and_tensors(run_dir):
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))
    with pytest.raises(Mask3DError):
        read_bundle_proposals(write_pt(run_dir / "a.pt", None, pickle.dumps([Evil()], protocol=2)))
    with pytest.raises(Mask3DError):
        read_bundle_proposals(write_pt(run_dir / "b.pt", {"not": "a list"}))
    with pytest.raises(Mask3DError):
        read_bundle_proposals(run_dir / "missing.pt")


@pytest.mark.parametrize("mode", ["masks", "labels"])
def test_propose_mask3d_from_bundle(run_dir, mode):
    p = write_pt(run_dir / "scene_x.pt", PROPS)
    src = load_bundle_source(scene("boxes3"), mode, p)
    assert src.available and src.describe()["checkpoint_id"] == BUNDLE_CHECKPOINT
    from point_cloud_skill.tools import ToolRegistry

    w = World(run_dir / "run", registry=ToolRegistry("T1", True, mask3d=src))
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    r = o.result
    assert r["n_candidates"] == 3                                  # the empty proposal is dropped
    assert [c["n"] for c in r["candidates"]] == [GREEN.size, RED.size, BLUE.size]   # file order
    assert all("score" not in c for c in r["candidates"]) and "score_min" not in r
    assert "no scores" in r["text"]
    text = json.dumps(r)
    assert ("crate" in text) == (mode == "labels") and ("predicted_class" in text) == (mode == "labels")
    st = w.ok("candidate.inspect", {"handles": ["ps:1/c:2"]}).result
    assert "score" not in json.dumps(st)


def test_fallback_when_bundle_has_no_file(run_dir):
    src = load_bundle_source(scene("boxes3"), "masks", run_dir / "none.pt", cache_root=run_dir / "cache",
                             checkpoint_id="fake_ckpt")
    assert not src.available and "fell back" in src.extra["bundle"]
    nofb = load_bundle_source(scene("boxes3"), "masks", None, fallback=False)
    assert not nofb.available and "no bundle proposals" in nofb.reason
    assert load_bundle_source(scene("boxes3"), "off", None).mode == "off"


@pytest.mark.skipif(PROPOSALS is None or not (PROPOSALS / "scene0011_00.pt").is_file(),
                    reason="Scan2Cap Mask3D proposals not configured")
def test_real_proposal_file_loads_and_fits_its_scene():
    from pcs_testdata import data_path

    from point_cloud_skill.data.scannet import read_ply_vertices

    props = read_bundle_proposals(PROPOSALS / "scene0011_00.pt")
    assert len(props) > 0 and all(set(d) >= {"segments"} for d in props)
    try:
        ply = (data_path("scannet") or Path("missing-scannet-root")) / "scene0011_00" / "scene0011_00_vh_clean_2.ply"
        n = len(read_ply_vertices(ply))
    except (KeyError, OSError) as e:
        pytest.skip(f"ScanNet scan not readable: {e}")
    ms = bundle_maskset(props, n_points=n, geometry_fingerprint="0" * 64)
    assert ms.n_masks == len(props) and int(ms.indices.max()) < n
