"""Real dataset scenes (skipped unless ``PCS_TEST_DATA_CONFIG`` names their roots, see ``tests/pcs_testdata.py``):
ScanNet scene0011_00, S3DIS Area_5/office_19, Structured3D val/scene_03000/room_171. Frames, vertex counts,
determinism across processes, and loading from a byte-identical copy of the listed source files."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pcs_testdata import data_path

from point_cloud_skill.data import copy_source, list_scenes, load_scene, scene_source, sha256_file
from point_cloud_skill.data.scannet import read_axis_alignment
from point_cloud_skill.scene import SceneStore

REPO = Path(__file__).resolve().parents[2]
SCANNET, S3DIS, S3D = data_path("scannet"), data_path("s3dis"), data_path("structured3d")
SCENES = [("scannet", "scene0011_00", SCANNET), ("s3dis", "Area_5/office_19", S3DIS),
          ("structured3d", "val/scene_03000/room_171", S3D)]


def _present(name, sid, root) -> bool:
    if root is None:
        return False
    try:
        scene_source(name, sid, root=root)
        return True
    except (OSError, ValueError):
        return False


def needs(name, sid, root):
    return pytest.mark.skipif(not _present(name, sid, root), reason=f"{name} {sid} not configured")


def fp(scene) -> str:
    return SceneStore(scene, seed=0).state.geometry_fingerprint


_CODE = """
import sys
from point_cloud_skill.data import load_scene
from point_cloud_skill.scene import SceneStore
s = load_scene(sys.argv[1], sys.argv[2], root=sys.argv[3])
print(SceneStore(s).state.geometry_fingerprint, s.n_points)
"""


@pytest.mark.parametrize("name,sid,root", SCENES)
def test_copy_gives_the_same_fingerprint_and_processes_agree(run_dir, name, sid, root):
    if not _present(name, sid, root):
        pytest.skip(f"{name} {sid} not configured")
    src = scene_source(name, sid, root=root)
    copy = copy_source(src, run_dir / "copy")
    try:
        assert [sha256_file(p) for p in copy.paths] == [sha256_file(p) for p in src.paths]
        a, b = src.load(), copy.load()
        assert fp(a) == fp(b) and np.array_equal(a.rgb, b.rgb) and a.scene_id == b.scene_id and a.meta == b.meta
        outs = {subprocess.run([sys.executable, "-c", _CODE, name, sid, str(r)], cwd=REPO, capture_output=True,
                               text=True, check=True).stdout.split()[0] for r in (root, copy.root)}
        assert outs == {fp(a)}
    finally:
        shutil.rmtree(run_dir / "copy", ignore_errors=True)


@needs("scannet", "scene0011_00", SCANNET)
def test_scannet_all_vertices_aligned_frame():
    s = load_scene("scannet", "scene0011_00", root=SCANNET)
    src = scene_source("scannet", "scene0011_00", root=SCANNET)
    assert src.files == ("scene0011_00/scene0011_00_vh_clean_2.ply", "scene0011_00/scene0011_00.txt")
    assert s.n_points == 237360 and np.array_equal(s.source_index, np.arange(s.n_points))
    from plyfile import PlyData

    v = PlyData.read(str(src.paths[0]))["vertex"].data
    raw = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    a = read_axis_alignment(src.paths[1])
    assert np.allclose(a[3], [0, 0, 0, 1]) and np.allclose(a[2, :3], [0, 0, 1])  # yaw only
    assert np.array_equal(s.coord.source_to_world_matrix(), a)
    assert np.allclose(s.xyz, raw @ a[:3, :3].T + a[:3, 3], atol=1e-9)
    assert abs(np.percentile(s.xyz[:, 2], 1)) < 0.1 and 2.0 < np.ptp(s.xyz[:, 2]) < 4.0
    assert "scene0011_00" in list_scenes("scannet", SCANNET, split="val")


@needs("s3dis", "Area_5/office_19", S3DIS)
def test_s3dis_office19():
    s = load_scene("s3dis", "Area_5/office_19", root=S3DIS)
    room = S3DIS / "Area_5" / "office_19"
    src = np.load(room / "coord.npy", mmap_mode="r")
    assert 100_000 < s.n_points < len(src) and s.meta["voxel_m"] == 0.02
    assert np.array_equal(s.xyz, np.asarray(src[s.source_index], dtype=np.float64))
    assert len(np.unique(np.floor(s.xyz / 0.02).astype(np.int64), axis=0)) == s.n_points
    assert "Area_5/office_19" in list_scenes("s3dis", S3DIS, split="Area_5")


@needs("structured3d", "val/scene_03000/room_171", S3D)
def test_structured3d_room171_metric_z_up():
    s = load_scene("structured3d", "val/scene_03000/room_171", root=S3D)
    ext = s.xyz.max(0) - s.xyz.min(0)
    assert 2.0 <= ext[:2].max() <= 15.0 and 2.0 <= ext[2] <= 4.0
    z = s.xyz[:, 2]
    assert abs(np.percentile(z, 1)) < 0.05
    assert np.mean(np.abs(s.normals[z < np.percentile(z, 2), 2])) > 0.9
