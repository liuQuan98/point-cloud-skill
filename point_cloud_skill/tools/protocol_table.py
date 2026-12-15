"""The normative ``pch/1`` protocol data that the tests check the implementation against.

A frozen copy of two parts of the protocol specification, so the checks run in any clone:

- :data:`PROTOCOL_TOOLS`: the section F tool table, one row per tool: the name, the argument names the table lists
  (optional ones included), and the track column (``T0``, ``T1``, ``edit`` or ``all``). The tool specs
  (:mod:`point_cloud_skill.tools.specs`) must match it (``tests/tools/test_tools_specs.py``, ``tests/testing/test_golden.py``).
- :data:`SECTION_H_EXAMPLES`: the worked examples of section H, verbatim from ``**Example 1`` to the end. The golden
  episodes ``point_cloud_skill/testing/golden_cases/episode_protocol_h_example{1,2}.json`` (which the prompt projects as its section H) must
  reproduce them exactly (``tests/testing/test_golden.py``, ``tests/agent/test_agent_prompt.py``).

Nothing imports this module at runtime. When the protocol changes, change this file in the same commit as the specs,
the golden episodes and the prompt templates.
"""

from __future__ import annotations

from typing import NamedTuple


class ProtocolTool(NamedTuple):
    """One row of the section F tool table."""

    name: str
    args: tuple[str, ...]
    track: str  #: ``T0``, ``T1``, ``edit`` or ``all``


#: Section F, in table order.
PROTOCOL_TOOLS: tuple[ProtocolTool, ...] = (
    ProtocolTool("view.preset", ("preset", "projection", "focus", "radius_m", "variants", "markers"), "T0"),
    ProtocolTool("view.set", ("eye", "target", "up", "fov_v_deg", "ortho_height_m", "variants", "markers"), "T0"),
    ProtocolTool("view.orbit", ("d_yaw_deg", "d_pitch_deg", "zoom", "variants", "markers"), "T0"),
    ProtocolTool("view.ego", ("d_yaw_deg", "d_pitch_deg", "fov_v_deg", "variants", "markers"), "T0"),
    ProtocolTool("view.crop", ("box", "clear", "cutaway"), "T0"),
    ProtocolTool("select.pick", ("render_id", "pixel", "radius_px"), "T0"),
    ProtocolTool("select.save", ("source", "name", "label", "confidence"), "T0"),
    ProtocolTool("select.show", ("handles", "preset"), "T0"),
    ProtocolTool("candidate.propose", ("scale", "region"), "T1"),
    ProtocolTool("candidate.inspect", ("render_id", "marks", "handles", "mode"), "T1"),
    ProtocolTool("candidate.children", ("handle",), "T1"),
    ProtocolTool("select.from_candidates", ("render_id", "marks", "handles"), "T1"),
    ProtocolTool("select.grow", ("seeds", "negative", "max_radius_m"), "T1"),
    ProtocolTool("select.combine", ("op", "a", "b"), "T1"),
    ProtocolTool("select.region", ("render_id", "box", "polygon", "snap"), "T1"),
    ProtocolTool("measure.distance", ("a", "b", "definition"), "T1"),
    ProtocolTool("measure.box", ("handle",), "T1"),
    ProtocolTool("measure.height", ("handle", "reference"), "T1"),
    ProtocolTool("relation.query", ("a", "b", "predicate", "frame", "definition", "threshold_m", "axis"), "T1"),
    ProtocolTool("edit.transform", ("handle", "translate", "rotate_z_deg", "frame", "pivot"), "edit"),
    ProtocolTool("edit.delete", ("handle",), "edit"),
    ProtocolTool("edit.undo", (), "edit"),
    ProtocolTool("storage.delete", ("renders", "scene_copy", "force"), "all"),
    ProtocolTool("storage.regenerate", ("renders",), "all"),
    ProtocolTool("answer.final", ("answer", "grounding", "confidence", "limitations", "abstain", "cleanup"), "all"),
)

#: Section H from ``**Example 1`` to the end, verbatim (no trailing newline).
SECTION_H_EXAMPLES: str = """**Example 1: inspect, save, grounded answer within what was verified.**

```text
OBS o:3  status ok  scene_rev 0  images: [1] r:4 marked 640x478, marks {"1":"ps:1/c:1",…,"6":"ps:1/c:6"}  budget {requests_left:6}
```
```json
{"tool":"candidate.inspect","args":{"render_id":"r:4","marks":[2,5],"mode":"context"}}
```
```text
OBS o:4  status ok  result {"ps:1/c:2":{"n":2210,"size_m":[0.61,0.58,0.93],"visible_fraction":0.62},"ps:1/c:5":{"n":410,"size_m":[0.12,0.10,0.45]}}  images: [1] r:5 highlight …
```
```json
{"tool":"select.save","args":{"source":"ps:1/c:2","name":"stool"},"memo":"c:5 looks like a lamp base, not part of the stool"}
```
```text
OBS o:5  status ok  created ["sel:1"]  ledger {"sel:1":{"name":"stool","n_active":2210,"valid":true}} …
```
```json
{"tool":"answer.final","args":{"answer":"The selected candidate appears to be a stool.","grounding":[{"handle":"sel:1","role":"target"}],"confidence":0.7,"limitations":"The selection's completeness is unverified (62% visible); this does not establish a room-wide stool count."}}
```

**Example 2: injected failure. The stale pick shows what *not* to do; the recovery is the refresh.**

```text
OBS o:7  status ok  scene_rev 2  result {"moved":"sel:1","affected_selections":["sel:1"]}  images: [1] r:9 after …
```
```json
{"tool":"select.pick","args":{"render_id":"r:6","pixel":[402,233]}}
```
```text
OBS o:8  status error  state_changed false  scene_rev 2  error {"code":"STALE_RENDER","message":"r:6 shows scene_rev 1; current is 2","retryable":true,"suggested_tools":["view.preset","view.set"]}
```
```json
{"tool":"view.preset","args":{"preset":"top","projection":"ortho"}}
```"""

__all__ = ["PROTOCOL_TOOLS", "SECTION_H_EXAMPLES", "ProtocolTool"]
