"""The Open3D offscreen probe: ``EGL_PLATFORM`` set only on Linux without a display, a crashed child process read as
"not available" with the useful reason, the result cached, and the GIF overview drawn on the CPU without ever touching
Open3D in-process when the probe fails."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from point_cloud_skill.render import o3d_offscreen as o3o


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch):
    monkeypatch.setattr(o3o, "_cache", {})


@pytest.mark.parametrize("platform, env, expected", [
    ("linux", {}, "surfaceless"),
    ("linux", {"DISPLAY": ":0"}, None),
    ("linux", {"WAYLAND_DISPLAY": "wayland-0"}, None),
    ("linux", {"EGL_PLATFORM": "device"}, "device"),          # the user's own choice is kept
    ("darwin", {}, None),
    ("win32", {}, None),
])
def test_prepare_env(monkeypatch, platform, env, expected):
    monkeypatch.setattr(sys, "platform", platform)
    assert o3o.prepare_env(dict(env)).get("EGL_PLATFORM") == expected


def test_reason_prefers_the_loader_error_and_names_the_signal():
    stderr = ("libEGL debug: MESA-LOADER: failed to open /usr/lib/x86_64-linux-gnu/dri/swrast_dri.so: /env/lib/"
              "libstdc++.so.6: version `GLIBCXX_3.4.30' not found (required by /lib/libLLVM-15.so.1)\n"
              "libEGL warning: MESA-LOADER: failed to open swrast: /usr/lib/dri/swrast_dri.so: cannot open shared "
              "object file: No such file or directory\n"
              "eglInitialize failed\n")
    why = o3o._reason(stderr, -11)
    assert why.startswith("MESA-LOADER: failed to open") and "GLIBCXX_3.4.30" in why, why
    assert why.endswith("crashed with SIGSEGV"), why
    assert o3o._reason("eglInitialize failed\n", 139) == "eglInitialize failed; crashed (exit 139)"
    assert o3o._reason("", 1) == "exit 1"


def test_a_crashing_probe_is_not_available(monkeypatch):
    """A real segmentation fault in the child, as Open3D's EGL start-up does in a sandbox without a GPU."""
    monkeypatch.setattr(o3o, "PROBE_SCRIPT", "import os, signal, sys\nprint('eglInitialize failed', file=sys.stderr, "
                                             "flush=True)\nos.kill(os.getpid(), signal.SIGSEGV)\n")
    ok, why = o3o.probe()
    assert not ok and "eglInitialize failed" in why and ("SIGSEGV" in why or "139" in why), why


def test_probe_ok_is_cached_and_passes_the_egl_setting(monkeypatch):
    calls = []

    def fake_run(args, **kw):
        calls.append(kw["env"])
        return subprocess.CompletedProcess(args, 0, stdout="ok\nEGL(1.5)\n", stderr="")

    monkeypatch.setattr(sys, "platform", "linux")
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "EGL_PLATFORM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert o3o.probe() == (True, "")
    assert o3o.probe() == (True, "")
    assert len(calls) == 1 and calls[0]["EGL_PLATFORM"] == "surfaceless"
    assert o3o.probe(cached=False) == (True, "") and len(calls) == 2


def test_gif_overview_uses_the_cpu_when_the_probe_fails(monkeypatch, capsys):
    from point_cloud_skill.data import load_scene
    from point_cloud_skill.gif import make_gif
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime.observe import ImagePolicy, default_camera
    from point_cloud_skill.scene import SceneStore

    def no_open3d(*a, **k):
        pytest.fail("Open3D must not be used in-process after a failed probe")

    monkeypatch.setattr(o3o, "probe", lambda *a, **k: (False, "eglInitialize failed; crashed with SIGSEGV"))
    monkeypatch.setattr(Renderer, "_o3d_rgb", no_open3d)
    st = SceneStore(load_scene("synthetic", "boxes3"), seed=0).state
    cam = default_camera(st, ImagePolicy())
    rgb, ids = make_gif.render_overview(st, cam, None, "o3d")
    assert rgb.shape == (cam.height, cam.width, 3) and int(np.asarray(rgb).std()) > 0 and (ids >= 0).any()
    err = capsys.readouterr().err
    assert "not available here (eglInitialize failed; crashed with SIGSEGV)" in err and "CPU renderer" in err
