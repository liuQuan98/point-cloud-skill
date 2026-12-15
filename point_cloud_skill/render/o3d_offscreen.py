"""Whether Open3D offscreen rendering works here, found out without risking the calling process.

Open3D's ``OffscreenRenderer`` needs an EGL context. Where EGL cannot start (a sandbox without GPU device nodes and a
software driver that fails to load, for example), Open3D 0.19 and Open3D 0.18 without ``EGL_PLATFORM=surfaceless``
crash the process with a segmentation fault instead of raising, so a ``try``/``except`` around the renderer cannot fall
back. :func:`probe` therefore renders once in a child process; callers use Open3D in their own process only after it
succeeded.

:func:`prepare_env` sets ``EGL_PLATFORM=surfaceless`` on Linux when there is no display and the variable is unset:
EGL then needs neither a display server nor a GPU (Open3D 0.18 bundles a software driver). It is applied before every
Open3D render and to the probe's environment, so both see the same setting.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Mapping, MutableMapping

#: The Open3D version pcs is tested with (it bundles its own EGL and software OpenGL driver).
TESTED_VERSION = "0.18"

#: Renders a few coloured points offscreen and prints "ok" when the image is not blank. Imports only numpy and Open3D.
PROBE_SCRIPT = r"""
import numpy as np
import open3d as o3d
import open3d.visualization.rendering as R
r = R.OffscreenRenderer(64, 48)
r.scene.set_background([0.0, 0.0, 0.0, 1.0])
xyz = np.array([[x, y, 0.0] for x in np.linspace(-0.5, 0.5, 9) for y in np.linspace(-0.5, 0.5, 9)])
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
pc.colors = o3d.utility.Vector3dVector(np.tile([[1.0, 0.5, 0.0]], (len(xyz), 1)))
mat = R.MaterialRecord()
mat.shader = "defaultUnlit"
mat.point_size = 4.0
r.scene.add_geometry("pc", pc, mat)
r.scene.camera.look_at([0, 0, 0], [0, 0, 2], [0, 1, 0])
img = np.asarray(r.render_to_image())
assert img.ndim == 3 and int(img[..., :3].std()) > 0, "blank image"
print("ok", flush=True)
"""

_cache: dict[tuple[str | None, ...], tuple[bool, str]] = {}


def prepare_env(env: MutableMapping[str, str] | None = None) -> MutableMapping[str, str]:
    """Set ``EGL_PLATFORM=surfaceless`` in ``env`` (default: this process's environment) on Linux when neither
    ``DISPLAY`` nor ``WAYLAND_DISPLAY`` is set and ``EGL_PLATFORM`` is unset. Returns ``env``."""
    env = os.environ if env is None else env
    if sys.platform.startswith("linux") and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        env.setdefault("EGL_PLATFORM", "surfaceless")
    return env


def _key(env: Mapping[str, str]) -> tuple[str | None, ...]:
    return (sys.executable, *(env.get(k) for k in ("EGL_PLATFORM", "DISPLAY", "WAYLAND_DISPLAY", "LD_LIBRARY_PATH",
                                                   "LD_PRELOAD")))


def _reason(stderr: str, returncode: int) -> str:
    """The most useful line of a failed probe: a driver that failed to load for a reason other than a missing file
    (e.g. a ``libstdc++`` too old for the system's Mesa), else the last line; plus how the process ended."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    loader = [ln for ln in lines if "failed to open" in ln and "cannot open shared object file" not in ln]
    line = (loader or lines or [""])[0 if loader else -1]
    if line.startswith("libEGL debug: "):
        line = line[len("libEGL debug: "):]
    end = ""
    if returncode < 0:
        try:
            end = f"crashed with {signal.Signals(-returncode).name}"
        except ValueError:
            end = f"killed by signal {-returncode}"
    elif returncode in (139, 134):                         # a shell reporting 128 + SIGSEGV / SIGABRT
        end = f"crashed (exit {returncode})"
    elif returncode:
        end = f"exit {returncode}"
    return "; ".join(p for p in (line[:300], end) if p) or "no output"


def probe(timeout: float = 120.0, *, cached: bool = True) -> tuple[bool, str]:
    """``(ok, detail)``: whether Open3D renders offscreen in a child process with this process's environment after
    :func:`prepare_env`. ``detail`` is empty when ``ok``, else why not. Cached per interpreter and EGL setting unless
    ``cached`` is false (the fresh result is cached either way)."""
    env = prepare_env(dict(os.environ))
    key = _key(env)
    if cached and key in _cache:
        return _cache[key]
    env["EGL_LOG_LEVEL"] = env.get("EGL_LOG_LEVEL") or "debug"       # Mesa then names the real loader error
    try:
        r = subprocess.run([sys.executable, "-c", PROBE_SCRIPT], capture_output=True, text=True, timeout=timeout,
                           env=env)
        good = r.returncode == 0 and "ok" in r.stdout.split()        # native libraries may print after "ok"
        result = (True, "") if good else (False, _reason(r.stderr or "", r.returncode))
    except subprocess.TimeoutExpired:
        result = (False, f"no answer within {timeout:g} s")
    except OSError as e:
        result = (False, str(e))
    _cache[key] = result
    return result
