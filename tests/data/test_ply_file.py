"""The ``file`` adapter: PLY point clouds (float/double x y z, optional uchar colour), round trips through the
writers people use (Open3D, plyfile, ascii, big-endian), and the errors for everything else."""

from __future__ import annotations

import numpy as np
import pytest
from ply_writers import write_points_ply

from point_cloud_skill.data import PlyFormatError, list_scenes, load_scene, read_ply_vertices, read_point_ply


def _cloud(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-3, 3, (n, 3)), rng.integers(0, 256, (n, 3), dtype=np.uint8)


@pytest.mark.parametrize("fmt", ["binary_little_endian", "binary_big_endian", "ascii"])
@pytest.mark.parametrize("xyz_type", ["float", "double"])
def test_round_trip(run_dir, fmt, xyz_type):
    xyz, rgb = _cloud()
    p = write_points_ply(run_dir / "c.ply", xyz, rgb, fmt=fmt, xyz_type=xyz_type, extra=True, faces=True)
    s = load_scene("file", str(p))
    want = xyz.astype(np.float32).astype(np.float64) if xyz_type == "float" else xyz
    assert s.scene_id == "file:c.ply" and s.adapter == "file" and s.n_points == len(xyz)
    assert np.array_equal(s.xyz, want) and np.array_equal(s.rgb, rgb)
    assert np.array_equal(s.source_index, np.arange(len(xyz))) and s.normals is None
    assert s.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    assert s.meta == {"n_source": len(xyz), "has_rgb": True}


def test_without_colour_and_relative_to_root(run_dir):
    xyz, _ = _cloud(50)
    write_points_ply(run_dir / "sub" / "nocolour.ply", xyz)
    s = load_scene("file", "sub/nocolour.ply", root=run_dir)
    assert s.rgb is None and s.meta["has_rgb"] is False and s.scene_id == "file:nocolour.ply"
    xyz2, rgb = read_point_ply(run_dir / "sub" / "nocolour.ply")
    assert rgb is None and np.array_equal(xyz2, xyz.astype(np.float32).astype(np.float64))
    write_points_ply(run_dir / "sub" / "b.PLY", xyz)
    (run_dir / "sub" / "notes.txt").write_text("x")
    assert list_scenes("file", run_dir / "sub") == ["b.PLY", "nocolour.ply"]


def test_open3d_written_file(run_dir):
    o3d = pytest.importorskip("open3d")
    xyz, rgb = _cloud(100)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb / 255.0)
    pcd.normals = o3d.utility.Vector3dVector(np.tile([0.0, 0.0, 1.0], (len(xyz), 1)))
    for ascii_ in (False, True):
        p = run_dir / f"o3d_{ascii_}.ply"
        assert o3d.io.write_point_cloud(str(p), pcd, write_ascii=ascii_)
        s = load_scene("file", str(p))
        assert np.allclose(s.xyz, xyz, atol=1e-9 if not ascii_ else 1e-6) and np.array_equal(s.rgb, rgb)


def test_plyfile_reference_and_fast_path(run_dir):
    from plyfile import PlyData

    xyz, rgb = _cloud(64)
    p = write_points_ply(run_dir / "b.ply", xyz, rgb, faces=True)
    fast = read_ply_vertices(p)
    ref = PlyData.read(str(p))["vertex"].data
    for k in ("x", "y", "z", "red", "green", "blue"):
        assert np.array_equal(fast[k], ref[k])


def test_errors(run_dir):
    xyz, rgb = _cloud(20)
    with pytest.raises(FileNotFoundError):
        load_scene("file", str(run_dir / "missing.ply"))
    (run_dir / "cloud.pcd").write_text("# .PCD v0.7\n")
    with pytest.raises(ValueError, match="not a .ply file"):
        load_scene("file", str(run_dir / "cloud.pcd"))
    (run_dir / "fake.ply").write_bytes(b"not a ply\n")
    with pytest.raises(PlyFormatError, match="not a PLY file"):
        load_scene("file", str(run_dir / "fake.ply"))
    (run_dir / "trunc.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 3\n")
    with pytest.raises(PlyFormatError, match="truncated"):
        load_scene("file", str(run_dir / "trunc.ply"))
    (run_dir / "noverts.ply").write_bytes(b"ply\nformat ascii 1.0\nelement face 0\n"
                                          b"property list uchar int vertex_indices\nend_header\n")
    with pytest.raises(PlyFormatError, match="no vertex element"):
        load_scene("file", str(run_dir / "noverts.ply"))
    p = write_points_ply(run_dir / "int.ply", np.round(xyz), rgb, xyz_type="int")
    with pytest.raises(PlyFormatError, match="not float or double"):
        load_scene("file", str(p))
    p = write_points_ply(run_dir / "short_colour.ply", xyz, (rgb * 100).astype(np.uint16), rgb_type="ushort")
    with pytest.raises(PlyFormatError, match="must be uchar"):
        load_scene("file", str(p))
    p = write_points_ply(run_dir / "empty.ply", np.zeros((0, 3)))
    with pytest.raises(PlyFormatError, match="no points"):
        load_scene("file", str(p))
    bad = xyz.copy()
    bad[3, 1] = np.nan
    p = write_points_ply(run_dir / "nan.ply", bad)
    with pytest.raises(PlyFormatError, match="non-finite"):
        load_scene("file", str(p))
    # missing properties and an incomplete colour triple
    head = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n{}end_header\n1 2 {}\n"
    (run_dir / "noz.ply").write_text(head.format("", ""))
    with pytest.raises(PlyFormatError, match=r"\['z'\] are missing"):
        load_scene("file", str(run_dir / "noz.ply"))
    (run_dir / "red.ply").write_text(head.format("property float z\nproperty uchar red\n", "3 255"))
    with pytest.raises(PlyFormatError, match="needs all of red, green, blue"):
        load_scene("file", str(run_dir / "red.ply"))
    with pytest.raises(TypeError):
        load_scene("file", str(write_points_ply(run_dir / "ok.ply", xyz)), voxel_m=0.1)
