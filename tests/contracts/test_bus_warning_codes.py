"""Every warning code emitted on the bus is agent-facing or listed in BUS_WARNING_CODES."""

import re
from pathlib import Path

from point_cloud_skill.contracts import BUS_WARNING_CODES, WARNING_CODES


def test_bus_warning_codes_are_declared():
    root = Path(__file__).resolve().parents[2] / "point_cloud_skill"
    pat = re.compile(r'EventType\.WARNING,\s*\{\s*"code":\s*"([A-Z_]+)"')
    found = {m.group(1) for p in root.rglob("*.py") for m in pat.finditer(p.read_text(encoding="utf-8"))}
    assert found, "the scan found no warning emissions (pattern drifted?)"
    assert found <= set(WARNING_CODES) | set(BUS_WARNING_CODES), sorted(found - set(WARNING_CODES) - set(BUS_WARNING_CODES))
    assert not set(BUS_WARNING_CODES) & set(WARNING_CODES)
