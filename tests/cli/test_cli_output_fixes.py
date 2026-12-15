"""``pcs check`` reads the Open3D probe's verdict even when native code prints after it; ``pcs gif`` leaves out
empty fields like every other command."""

from __future__ import annotations

import subprocess

import pytest

from pcs_session_helpers import act, start_synth
from point_cloud_skill.session import api


def test_check_probe_ok_with_trailing_native_output(ws, monkeypatch):
    pytest.importorskip("open3d")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="[Open3D INFO] EGL headless mode enabled.\nok\n"
                                                           "FEngine (64 bits) created\nEGL(1.5)\nOpenGL(4.1)\n",
                                           stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    report, ok = api.check()
    assert ok and report["renderer"]["gif_overview"].startswith("ok"), report["renderer"]


def test_check_reports_a_crashing_probe_with_its_reason(ws, monkeypatch):
    """The probe crashed (Open3D 0.19 in a sandbox without a GPU): the report gives Mesa's real error and how the
    child ended, says that pcs gif falls back, and no longer suggests EGL_PLATFORM (pcs sets it itself)."""
    pytest.importorskip("open3d")
    from point_cloud_skill.render import o3d_offscreen

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, -11, stdout="", stderr=(
            "libEGL debug: MESA-LOADER: failed to open /usr/lib/dri/swrast_dri.so: /env/lib/libstdc++.so.6: version "
            "`GLIBCXX_3.4.30' not found (required by /lib/libLLVM-15.so.1)\neglInitialize failed\n"))

    monkeypatch.setattr(o3d_offscreen, "_cache", {})
    monkeypatch.setattr(subprocess, "run", fake_run)
    report, _ok = api.check()
    line = report["renderer"]["gif_overview"]
    assert line.startswith("CPU fallback: pcs gif draws the overview with the CPU renderer"), line
    assert "GLIBCXX_3.4.30" in line and "SIGSEGV" in line and "EGL_PLATFORM" not in line, line


def test_gif_output_has_no_empty_fields(ws):
    _out, sid, _sdir = start_synth()
    act(sid, {"tool": "view.preset", "args": {"preset": "top"}})
    out = api.gif(sid, backend="cpu")
    assert "rerendered" not in out and all(v is not None for v in out.values()), out
