"""Adapters with explicit roots (ScanNet, S3DIS, Structured3D, synthetic) on tiny datasets written in their own
layouts, the registry, source-file lists, and loading from a byte-identical copy of the listed files."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from ply_writers import write_points_ply

from point_cloud_skill.contracts import CoordinateContract
from point_cloud_skill.data import (
    DatasetAdapter,
    LoadedScene,
    copy_source,
    get_adapter,
    list_adapters,
    list_scenes,
    load_scene,
    register_adapter,
    scene_source,
    sha256_file,
    voxel_representatives,
)
from point_cloud_skill.data.scannet import split_ids
from point_cloud_skill.scene import SceneStore, fixtures

REPO = Path(__file__).resolve().parents[2]
AXIS = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, -0.5], [0, 0, 0, 1]], float)
AXIS_LINE = "axisAlignment = " + " ".join(f"{v:g}" for v in AXIS.ravel())


def write_scannet_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, *, with_faces: bool = True) -> None:
    """A ``_vh_clean_2.ply``-like binary mesh: float x y z, uchar red green blue alpha, one face."""
    n = len(xyz)
    head = ["ply", "format binary_little_endian 1.0", "comment test", f"element vertex {n}", "property float x",
            "property float y", "property float z", "property uchar red", "property uchar green",
            "property uchar blue", "property uchar alpha"]
    if with_faces:
        head += ["element face 1", "property list uchar int vertex_indices"]
    head += ["end_header"]
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                   ("alpha", "u1")])
    rec = np.zeros(n, dtype=dt)
    rec["x"], rec["y"], rec["z"] = xyz.T
    rec["red"], rec["green"], rec["blue"], rec["alpha"] = *rgb.T, 255
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        f.write(rec.tobytes())
        if with_faces:
            f.write(np.uint8(3).tobytes() + np.array([0, 1, 2], "<i4").tobytes())


def make_scannet(root: Path, scene: str = "scene0999_00", axis: bool = True, n: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-2, 2, (n, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (n, 3), dtype=np.uint8)
    d = root / scene
    write_scannet_ply(d / f"{scene}_vh_clean_2.ply", xyz, rgb)
    (d / f"{scene}.txt").write_text((AXIS_LINE + "\n" if axis else "") + "sceneType = Test\n")
    # files a load must not need (other ScanNet downloads in the scan folder)
    (d / f"{scene}.aggregation.json").write_text("{}")
    (d / f"{scene}_vh_clean_2.0.010000.segs.json").write_text("{}")
    return xyz, rgb


def make_room(room: Path, n: int = 800, seed: int = 0, normals: bool = True, color_dtype=np.uint8):
    rng = np.random.default_rng(seed)
    room.mkdir(parents=True, exist_ok=True)
    xyz = rng.uniform(0, 3, (n, 3)).astype(np.float32)
    np.save(room / "coord.npy", xyz)
    np.save(room / "color.npy", rng.integers(0, 256, (n, 3)).astype(color_dtype))
    if normals:
        nn = rng.normal(size=(n, 3)).astype(np.float32)
        np.save(room / "normal.npy", nn / np.linalg.norm(nn, axis=1, keepdims=True))
    np.save(room / "segment.npy", np.zeros(n, np.int16))  # present in the dataset, never read
    np.save(room / "instance.npy", np.zeros(n, np.int16))
    return xyz


def fingerprint(scene: LoadedScene) -> str:
    return SceneStore(scene, seed=0).state.geometry_fingerprint


def same_scene(a: LoadedScene, b: LoadedScene) -> None:
    assert fingerprint(a) == fingerprint(b)
    assert np.array_equal(a.xyz, b.xyz) and np.array_equal(a.source_index, b.source_index)
    for k in ("rgb", "normals"):
        x, y = getattr(a, k), getattr(b, k)
        assert (x is None and y is None) or np.array_equal(x, y), k
    assert a.scene_id == b.scene_id and a.adapter == b.adapter and a.meta == b.meta
    assert np.array_equal(a.coord.source_to_world_matrix(), b.coord.source_to_world_matrix())


# ------------------------------------------------------------------------------------------------ registry
def test_registry():
    assert {"file", "scannet", "s3dis", "structured3d", "synthetic"} <= set(list_adapters())
    assert "scannet_neutral" not in list_adapters()
    with pytest.raises(KeyError, match="unknown dataset"):
        get_adapter("nope")

    @register_adapter
    class Tiny(DatasetAdapter):
        name, version, needs_root = "tiny_test", "0", False

        def load(self, scene_id, *, root=None, **opts):
            return LoadedScene(xyz=np.zeros((2, 3)), rgb=None, normals=None, coord=CoordinateContract(),
                               source_index=np.arange(2), scene_id=f"tiny_test:{scene_id}", adapter=self.name,
                               adapter_version=self.version)

    assert load_scene("tiny_test", "a").n_points == 2
    src = scene_source("tiny_test", "a")
    assert src.root is None and src.files == () and src.paths == [] and src.load().n_points == 2
    with pytest.raises(NotImplementedError):
        Tiny().list_scenes()


def test_dataset_adapters_need_an_existing_root(run_dir):
    for name, sid in (("scannet", "scene0011_00"), ("s3dis", "Area_5/office_19"),
                      ("structured3d", "val/scene_03000/room_171")):
        with pytest.raises(ValueError, match="needs a root"):
            load_scene(name, sid)
        with pytest.raises(ValueError, match="needs a root"):
            scene_source(name, sid)
        with pytest.raises(ValueError, match="needs a root"):
            list_scenes(name)
        with pytest.raises(FileNotFoundError, match="not a folder"):
            load_scene(name, sid, root=run_dir / "missing")


def test_no_config_files_or_profiles():
    import point_cloud_skill.data as data

    assert not hasattr(data, "roots") and not (REPO / "point_cloud_skill" / "data" / "roots.py").exists()
    assert not (REPO / "configs" / "data.yaml").exists()


# ------------------------------------------------------------------------------------------------ ScanNet
def test_scannet_aligned_unaligned_absent(run_dir):
    root = run_dir / "scans"
    xyz, rgb = make_scannet(root)
    s = load_scene("scannet", "scene0999_00", root=root)
    assert s.scene_id == "scannet:scene0999_00" and s.n_points == 500 and s.normals is None
    assert np.allclose(s.xyz, xyz.astype(np.float64) @ AXIS[:3, :3].T + AXIS[:3, 3])
    assert np.array_equal(s.rgb, rgb) and np.array_equal(s.source_index, np.arange(500))
    assert np.array_equal(s.coord.source_to_world_matrix(), AXIS)
    assert s.meta == {"aligned": True, "axis_alignment": "applied", "voxel_m": None, "n_source": 500}
    raw = load_scene("scannet", "scene0999_00", root=str(root), aligned=False)
    assert np.array_equal(raw.xyz, xyz.astype(np.float64)) and raw.meta["axis_alignment"] == "not_applied"
    assert raw.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    (root / "scene0999_00" / "scene0999_00.txt").unlink()
    absent = load_scene("scannet", "scene0999_00", root=root)
    assert absent.meta["axis_alignment"] == "absent" and np.array_equal(absent.xyz, raw.xyz)


def test_scannet_voxel_ids_listing(run_dir):
    root = run_dir / "scans"
    make_scannet(root, "scene0999_00")
    make_scannet(root, "scene0011_00", seed=1)
    (root / "not_a_scene").mkdir()
    full = load_scene("scannet", "scene0999_00", root=root)
    v = load_scene("scannet", "scene0999_00", root=root, voxel_m=0.5)
    assert v.n_points < full.n_points and np.array_equal(v.xyz, full.xyz[v.source_index])
    assert len(np.unique(np.floor(v.xyz / 0.5).astype(np.int64), axis=0)) == v.n_points
    for bad in ("../scene0999_00", "scene0999_00/..", "scene11_00", "scene0999_00_vh_clean_2"):
        with pytest.raises(ValueError):
            load_scene("scannet", bad, root=root)
    with pytest.raises(FileNotFoundError):
        load_scene("scannet", "scene9999_99", root=root)
    with pytest.raises(TypeError):
        load_scene("scannet", "scene0999_00", root=root, bogus=1)
    assert list_scenes("scannet", root) == ["scene0011_00", "scene0999_00"]
    assert list_scenes("scannet", root, split="val") == ["scene0011_00"]
    assert list_scenes("scannet", root, split="train") == []


def test_official_splits_vendored():
    tr, va, te = split_ids("train"), split_ids("val"), split_ids("test")
    assert (len(tr), len(va), len(te)) == (1201, 312, 100)
    assert not (set(tr) & set(va)) and not (set(te) & (set(tr) | set(va)))
    assert "scene0011_00" in va and tr == sorted(tr)
    with pytest.raises(ValueError):
        split_ids("dev")


# ------------------------------------------------------------------------------------------------ S3DIS / S3D
def test_s3dis_rooms(run_dir):
    root = run_dir / "S3DIS"
    xyz = make_room(root / "Area_5" / "office_19")
    make_room(root / "Area_1" / "office_1", seed=1, normals=False, color_dtype=np.float32)
    s = load_scene("s3dis", "Area_5/office_19", root=root)  # default voxel 0.02
    assert s.scene_id == "s3dis:Area_5/office_19" and s.meta == {"voxel_m": 0.02, "n_source": 800}
    assert np.array_equal(s.xyz, xyz[s.source_index].astype(np.float64)) and s.normals.dtype == np.float32
    full = load_scene("s3dis", "Area_5/office_19", root=root, voxel_m=None)
    assert full.n_points == 800 and np.array_equal(full.source_index, np.arange(800))
    other = load_scene("s3dis", "Area_1/office_1", root=root, voxel_m=0)
    assert other.normals is None and other.rgb.dtype == np.uint8
    assert list_scenes("s3dis", root) == ["Area_1/office_1", "Area_5/office_19"]
    assert list_scenes("s3dis", root, split="Area_5") == ["Area_5/office_19"]
    with pytest.raises(ValueError):
        list_scenes("s3dis", root, split="Area_7")
    for bad in ("../Area_5/office_19", "Area_5/office_19/..", "Area_9/office_1", "office_19"):
        with pytest.raises(ValueError):
            load_scene("s3dis", bad, root=root)
    with pytest.raises(FileNotFoundError):
        load_scene("s3dis", "Area_5/office_20", root=root)


def test_structured3d_rooms(run_dir):
    root = run_dir / "Structured3D"
    xyz = make_room(root / "val" / "scene_03000" / "room_171")
    make_room(root / "train" / "scene_00001" / "room_2", seed=2)
    s = load_scene("structured3d", "val/scene_03000/room_171", root=root)
    assert s.scene_id == "structured3d:val/scene_03000/room_171" and s.n_points == 800
    assert np.array_equal(s.xyz, xyz.astype(np.float64)) and s.meta == {"voxel_m": None, "n_source": 800}
    v = load_scene("structured3d", "val/scene_03000/room_171", root=root, voxel_m=0.5)
    assert v.n_points < s.n_points and np.array_equal(v.xyz, s.xyz[v.source_index])
    assert list_scenes("structured3d", root) == ["train/scene_00001/room_2", "val/scene_03000/room_171"]
    assert list_scenes("structured3d", root, split="val") == ["val/scene_03000/room_171"]
    with pytest.raises(ValueError):
        list_scenes("structured3d", root, split="dev")
    for bad in ("../val/scene_03000/room_171", "scene_03000/room_171", "val/scene_3000/room_171"):
        with pytest.raises(ValueError):
            load_scene("structured3d", bad, root=root)


def test_synthetic():
    assert load_scene("synthetic", "boxes3") is fixtures.make("boxes3")
    assert load_scene("synthetic", "boxes3", root="/ignored") is fixtures.make("boxes3")
    assert list_scenes("synthetic") == sorted(fixtures.NAMES)
    src = scene_source("synthetic", "table_chairs")
    assert src.root is None and src.files == () and src.load() is fixtures.make("table_chairs")
    assert copy_source(src, "unused") is src
    with pytest.raises(KeyError):
        scene_source("synthetic", "nope")
    with pytest.raises(ValueError):
        list_scenes("synthetic", split="val")


# ------------------------------------------------------------------------------------------------ source files
def _datasets(run_dir: Path) -> list[tuple[str, str, Path, list[str]]]:
    make_scannet(run_dir / "scans")
    make_room(run_dir / "S3DIS" / "Area_5" / "office_19")
    make_room(run_dir / "S3D" / "val" / "scene_03000" / "room_171")
    write_points_ply(run_dir / "mine" / "cloud.ply", np.random.default_rng(3).uniform(0, 2, (300, 3)),
                     np.random.default_rng(4).integers(0, 256, (300, 3), dtype=np.uint8))
    return [
        ("scannet", "scene0999_00", run_dir / "scans",
         ["scene0999_00/scene0999_00_vh_clean_2.ply", "scene0999_00/scene0999_00.txt"]),
        ("s3dis", "Area_5/office_19", run_dir / "S3DIS",
         [f"Area_5/office_19/{n}" for n in ("coord.npy", "color.npy", "normal.npy")]),
        ("structured3d", "val/scene_03000/room_171", run_dir / "S3D",
         [f"val/scene_03000/room_171/{n}" for n in ("coord.npy", "color.npy", "normal.npy")]),
        ("file", "cloud.ply", run_dir / "mine", ["cloud.ply"]),
    ]


def test_source_files_and_copy_loads_the_same_scene(run_dir):
    for name, sid, root, files in _datasets(run_dir):
        src = scene_source(name, sid, root=root)
        assert src.adapter == name and src.scene_id == sid and src.files == tuple(files), name
        assert src.root == root.resolve() and src.paths == [root.resolve() / f for f in files]
        dest = run_dir / "copies" / name
        copy = copy_source(src, dest)
        assert copy.root == dest.resolve() and copy.files == src.files
        # only the listed files exist in the copy, byte-identical
        assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == sorted(files)
        assert [sha256_file(p) for p in copy.paths] == [sha256_file(p) for p in src.paths]
        same_scene(src.load(), copy.load())
        same_scene(load_scene(name, sid, root=root), load_scene(name, sid, root=dest))


def test_every_listed_file_is_read(run_dir):
    """Removing any listed file from a copy changes the loaded scene or makes the load fail."""
    for name, sid, root, files in _datasets(run_dir):
        base = load_scene(name, sid, root=root)
        for i, rel in enumerate(files):
            dest = run_dir / "drop" / name / str(i)
            copy_source(scene_source(name, sid, root=root), dest)
            (dest / rel).unlink()
            try:
                s = load_scene(name, sid, root=dest)
            except (FileNotFoundError, ValueError):
                continue
            changed = (s.meta != base.meta or (s.normals is None) != (base.normals is None)
                       or not np.array_equal(s.xyz, base.xyz))
            assert changed, (name, rel)


def test_file_source_from_an_absolute_path(run_dir):
    _, _, root, _ = _datasets(run_dir)[3]
    src = scene_source("file", str(root / "cloud.ply"))
    assert src.root == root.resolve() and src.scene_id == "cloud.ply" and src.files == ("cloud.ply",)
    shutil.copytree(root, run_dir / "elsewhere")
    same_scene(load_scene("file", str(root / "cloud.ply")), load_scene("file", "cloud.ply", root=run_dir / "elsewhere"))


# ------------------------------------------------------------------------------------------------ misc
def test_voxel_representative_rule():
    xyz = np.array([
        [0.1, 0.1, 0.1],   # 0  voxel (0,0,0), far from centre
        [0.5, 0.5, 0.4],   # 1  nearest to centre (0.5,0.5,0.5): d=0.1
        [0.5, 0.5, 0.6],   # 2  tie with 1 (d=0.1) -> smaller index 1 wins
        [1.5, 0.5, 0.5],   # 3  voxel (1,0,0), exactly at centre
        [-0.5, 0.5, 0.5],  # 4  voxel (-1,0,0): grid is anchored at the origin, negatives floor down
        [1.9, 0.9, 0.9],   # 5  voxel (1,0,0), farther
    ])
    assert voxel_representatives(xyz, 1.0).tolist() == [1, 3, 4]
    perm = np.array([5, 2, 0, 4, 1, 3])
    assert sorted(perm[voxel_representatives(xyz[perm], 1.0)].tolist()) == [2, 3, 4]
    with pytest.raises(ValueError):
        voxel_representatives(xyz, 0.0)


def test_no_hard_coded_dataset_paths():
    offenders = []
    for pkg in ("scene", "data", "questions"):
        for p in (REPO / "point_cloud_skill" / pkg).rglob("*.py"):
            if re.search(r"(?<![\w.])/(?:media|mnt|home)/", p.read_text(encoding="utf-8")):
                offenders.append(str(p))
    assert not offenders
