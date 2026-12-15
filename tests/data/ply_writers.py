"""PLY writers for the data tests (independent of the package's reader)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_points_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None, *, fmt: str = "binary_little_endian",
                     xyz_type: str = "float", rgb_type: str = "uchar", extra: bool = False,
                     faces: bool = False) -> Path:
    """A PLY point cloud: x y z of ``xyz_type`` (``float``/``double``/``int``), optional red green blue of
    ``rgb_type``, optional extra ``nx ny nz`` floats, optional one face; ``fmt`` ascii or binary of either endian."""
    np_t = {"float": "f4", "double": "f8", "int": "i4", "uchar": "u1", "ushort": "u2"}
    end = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "<"}[fmt]
    fields = [(k, xyz_type) for k in "xyz"]
    if rgb is not None:
        fields += [(k, rgb_type) for k in ("red", "green", "blue")]
    if extra:
        fields += [(k, "float") for k in ("nx", "ny", "nz")]
    n = len(xyz)
    head = ["ply", f"format {fmt} 1.0", "comment test", f"element vertex {n}"]
    head += [f"property {t} {k}" for k, t in fields]
    if faces:
        head += ["element face 1", "property list uchar int vertex_indices"]
    head.append("end_header")
    rec = np.zeros(n, dtype=np.dtype([(k, end + np_t[t]) for k, t in fields]))
    for i, k in enumerate("xyz"):
        rec[k] = xyz[:, i]
    if rgb is not None:
        for i, k in enumerate(("red", "green", "blue")):
            rec[k] = rgb[:, i]
    if extra:
        rec["nz"] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        if fmt == "ascii":
            for r in rec:
                f.write((" ".join(repr(float(v)) if isinstance(v, np.floating) else str(int(v)) for v in r) + "\n")
                        .encode())
            if faces:
                f.write(b"3 0 1 2\n")
        else:
            f.write(rec.tobytes())
            if faces:
                f.write(np.uint8(3).tobytes() + np.array([0, 1, 2], end + "i4").tobytes())
    return path
