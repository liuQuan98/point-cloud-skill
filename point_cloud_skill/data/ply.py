"""PLY reading: the ``vertex`` element of any PLY file, and the point-cloud form pcs accepts for user files.

:func:`read_ply_vertices` returns the vertex element as a numpy structured array (fast path for binary files whose
first element is ``vertex``, e.g. ScanNet's meshes; ``plyfile`` otherwise). :func:`read_point_ply` checks and
converts the one user format pcs reads: ``x``, ``y``, ``z`` as floating-point vertex properties (``float`` or
``double``) in metres with +Z up, and optionally ``red``, ``green``, ``blue`` as ``uchar``. Other vertex properties
(normals, alpha, ...) and other elements (faces) are ignored.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}

#: How a user point cloud must look (quoted in error messages).
FORMAT_HINT = ("pcs reads a PLY file whose vertices have floating-point properties x, y, z (float or double, metres, "
               "+Z up) and optionally uchar red, green, blue; convert other files first, e.g. with Open3D "
               "(open3d.io.write_point_cloud)")


class PlyFormatError(ValueError):
    """The file is not a PLY point cloud in the accepted form (the message says what is wrong and how to fix it)."""


def _header(path: Path) -> tuple[str | None, list[list], int]:
    """``(format, [[element name, count, [property tokens]]], byte offset of the data)``."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise PlyFormatError(f"{path}: not a PLY file (no 'ply' magic line). {FORMAT_HINT}")
        fmt, elements, cur = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise PlyFormatError(f"{path}: truncated PLY header")
            tok = line.decode("ascii", errors="replace").split()
            if not tok or tok[0] in ("comment", "obj_info"):
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1] if len(tok) > 1 else None
            elif tok[0] == "element":
                if len(tok) < 3:
                    raise PlyFormatError(f"{path}: malformed element line {line!r}")
                cur = [tok[1], int(tok[2]), []]
                elements.append(cur)
            elif tok[0] == "property" and cur is not None:
                cur[2].append(tok[1:])
        return fmt, elements, f.tell()


def read_ply_vertices(path: str | os.PathLike) -> np.ndarray:
    """Read the ``vertex`` element of a PLY file as a numpy structured array, in file order.

    Fast path: binary PLY whose first element is ``vertex`` with scalar properties only (ScanNet's layout); the
    vertex block is read directly, without parsing faces. Anything else falls back to ``plyfile``. Raises
    :class:`PlyFormatError` (a ValueError) for a file that is not PLY or has no vertex element.
    """
    path = Path(path)
    fmt, elements, offset = _header(path)
    endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt or "")
    if (endian and elements and elements[0][0] == "vertex"
            and all(len(p) == 2 and p[0] in _PLY_TYPES for p in elements[0][2])):
        dtype = np.dtype([(p[1], endian + _PLY_TYPES[p[0]]) for p in elements[0][2]])
        n = elements[0][1]
        data = np.fromfile(path, dtype=dtype, count=n, offset=offset)
        if len(data) != n:
            raise PlyFormatError(f"{path}: expected {n} vertices, file holds {len(data)}")
        return data
    if not any(e[0] == "vertex" for e in elements):
        raise PlyFormatError(f"{path}: the PLY file has no vertex element. {FORMAT_HINT}")
    from plyfile import PlyData  # slow path (parses every element)

    try:
        return np.asarray(PlyData.read(str(path))["vertex"].data)
    except Exception as e:  # plyfile raises several types for malformed bodies
        raise PlyFormatError(f"{path}: cannot read the PLY vertices: {e}") from None


def read_point_ply(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray | None]:
    """``(xyz float64[N,3], rgb uint8[N,3] or None)`` from a user PLY point cloud, in file order.

    Accepted: ``x``, ``y``, ``z`` of type ``float`` or ``double``; optionally all three of ``red``, ``green``,
    ``blue`` of type ``uchar``. Raises :class:`PlyFormatError` (with :data:`FORMAT_HINT`) for a non-PLY file, missing
    or non-floating coordinates, an incomplete or non-``uchar`` colour triple, no points, or non-finite coordinates.
    """
    path = Path(path)
    v = read_ply_vertices(path)
    names = v.dtype.names or ()
    missing = [k for k in ("x", "y", "z") if k not in names]
    if missing:
        raise PlyFormatError(f"{path}: vertex properties {missing} are missing (has {list(names)}). {FORMAT_HINT}")
    bad = [k for k in ("x", "y", "z") if v.dtype[k].kind != "f"]
    if bad:
        raise PlyFormatError(f"{path}: vertex properties {bad} are not float or double "
                             f"({[str(v.dtype[k]) for k in bad]}). {FORMAT_HINT}")
    if len(v) == 0:
        raise PlyFormatError(f"{path}: the point cloud has no points")
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    if not np.all(np.isfinite(xyz)):
        n_bad = int((~np.isfinite(xyz).all(axis=1)).sum())
        raise PlyFormatError(f"{path}: {n_bad} points have non-finite coordinates (NaN or inf); remove them first")
    colours = [k for k in ("red", "green", "blue") if k in names]
    if not colours:
        return xyz, None
    if len(colours) != 3:
        raise PlyFormatError(f"{path}: colour needs all of red, green, blue; found only {colours}. {FORMAT_HINT}")
    bad = [k for k in colours if v.dtype[k] != np.uint8]
    if bad:
        raise PlyFormatError(f"{path}: colour properties must be uchar (0-255), got "
                             f"{[str(v.dtype[k]) for k in bad]} for {bad}. {FORMAT_HINT}")
    return xyz, np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)


__all__ = ["FORMAT_HINT", "PlyFormatError", "read_ply_vertices", "read_point_ply"]
