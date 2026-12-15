"""Shared pytest fixtures.

Tests must never write outside the repository, so use ``run_dir`` (under the gitignored ``outputs/``) instead of
pytest's ``tmp_path``.
"""

import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
# shared test helpers (``pcs_testdata``: real-data paths) import by module name from any test folder
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def run_dir(request) -> Path:
    """A fresh, empty directory ``outputs/pytest/<test id>/`` inside the repository."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)[-120:]
    d = REPO / "outputs" / "pytest" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d
