"""Step captions: every registered tool has a sentence template (storage actions are never captioned), captions
carry no handles, JSON or codes, the ASCII sanitizer, and the closing sentences."""

from __future__ import annotations

from point_cloud_skill.gif import narrate
from point_cloud_skill.gif.make_gif import is_storage
from point_cloud_skill.gif.viewmodel import StepCard, ascii_text


def test_every_registered_tool_has_a_template():
    from point_cloud_skill.tools import ToolRegistry

    tools = set(ToolRegistry.default("T1", True).all_specs())
    missing = {t for t in tools if not is_storage(t)} - set(narrate.TEMPLATES)
    assert not missing, missing


def test_storage_prefix():
    assert is_storage("storage.delete") and is_storage("storage.regenerate")
    assert not is_storage("select.save") and not is_storage(None) and not is_storage("storage")


def test_caption_is_plain():
    c = StepCard(key="a:3", tool="select.save", status="ok", args={"source": "prev:1", "name": "board",
                                                                     "label": "board"},
                 created=["obj:1"], result={"saved": "obj:1", "n_active": 4004, "n_total": 4004},
                 observation_id="o:3")
    info = {"obj:1": {"label": "board", "n_active": 4004}}
    full = narrate.describe_card(c, info)
    plain = narrate.plain_card(c, info)
    assert "obj:1" in full and "obj:1" not in plain and "prev:1" not in plain
    assert "'board'" in plain and plain.isascii()
    assert c.obs_index == 3 and StepCard(key="x").obs_index is None


def test_errors_and_batches():
    c = StepCard(key="a:2", tool="measure.box", status="error", error_code="UNKNOWN_HANDLE",
                 error_message="sel:99 does not exist")
    assert narrate.describe_card(c).startswith("Rejected (measure.box): it used a handle that does not exist")
    assert narrate.describe_card(c, run_over=True).endswith("the session ended.")
    b = StepCard(key="a:5", tool="view.preset", status="ok", args={"preset": "top"}, batch_len=3, batch_index=1)
    assert narrate.describe_card(b).startswith("The agent sent 3 actions in one call: (1/3) ")
    assert narrate.describe_card(StepCard(key="a:9", tool="no.such", status="ok")).startswith("Ran no.such")


def test_outcome_sentences():
    assert narrate.outcome_sentence({"outcome": "answer"}) == "Session finished: the agent gave its final answer."
    assert narrate.outcome_sentence({"outcome": "no_answer", "reason": "ended"}) == \
        "Session ended without an answer (ended)."
    assert narrate.outcome_sentence({"outcome": "failed"}).startswith("Session failed")


def test_ascii_text():
    assert ascii_text("1.6 × 0.9 m — “ok”, 30°, café 中") == \
        '1.6 x 0.9 m - "ok", 30 deg, cafe ?'
