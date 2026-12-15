"""Engine bookkeeping: exact duplicates collapse before the final check, memos of not-run actions are kept, only actions
that ran are counted, a batch observation never names a not-run action, transcript write errors are counted in
``run.json``."""

from __future__ import annotations

import json

from rt_helpers import engine

from point_cloud_skill.contracts import ErrorCode, Event, EventType, RunState
from point_cloud_skill.contracts.wire import Memo
from point_cloud_skill.runtime.events import TranscriptWriter

S = RunState
FINAL_ARGS = {"answer": "x", "grounding": [], "confidence": 0.5, "limitations": "none"}


def _a(n: int, tool: str = "view.preset", args: dict | None = None, obs: str = "o:0", **kw) -> dict:
    d = {"protocol": "pch/1", "tool": tool,
         "args": {"preset": "top"} if args is None else args}
    d.update(kw)
    return d


def _reply(*acts: dict) -> str:
    return "\n".join(json.dumps(a, separators=(",", ":")) for a in acts)


def test_doubled_final_collapses_and_runs(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, "answer.final", FINAL_ARGS), _a(2, "answer.final", FINAL_ARGS)))
    assert o.status == "ok" and eng.state == S.FINISHED and eng.outcome["outcome"] == "answer"
    assert [e["status"] for e in o.batch] == ["ok", "not_run"]
    assert "duplicate of action 1" in o.batch[1]["reason"] and "code" not in o.batch[1]
    assert o.action_id == "a:1" and eng.agent_actions == 1


def test_final_with_another_action_is_still_final_in_batch(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    final = _a(2, "answer.final", FINAL_ARGS)
    o = eng.execute(_reply(_a(1), final, _a(3, "answer.final", FINAL_ARGS)))
    assert o.error.code == ErrorCode.FINAL_IN_BATCH and eng.state == S.RUNNING
    assert [e["status"] for e in o.batch] == ["ok", "not_run", "not_run"]
    assert o.batch[1]["code"] == "FINAL_IN_BATCH" and "duplicate of action 2" in o.batch[2]["reason"]


def test_observation_never_names_a_not_run_action(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, "answer.final", FINAL_ARGS), _a(2)))
    assert o.error.code == ErrorCode.FINAL_IN_BATCH
    assert [e["status"] for e in o.batch] == ["not_run", "not_run"]
    assert o.action_id is None and eng.agent_actions == 0
    eng.close()
    run = json.loads((run_dir / "run.json").read_text())
    assert run["metrics"]["actions"] == 0


def test_memos_of_not_run_actions_are_kept(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, memo="look top"), _a(2, "answer.final", FINAL_ARGS, memo="answer is x"),
                           _a(3, args={"preset": "left"}, memo="then left")))
    assert [e["status"] for e in o.batch] == ["ok", "not_run", "not_run"]
    memos = [m.to_dict() for m in eng.memos]
    assert memos == [{"text": "look top", "source": "o:0"},
                     {"text": "answer is x", "source": "o:0", "not_run": True},
                     {"text": "then left", "source": "o:0", "not_run": True}]
    assert o.to_dict()["ledger"]["memos"] == memos  # schema-valid and visible to the model
    assert Memo.from_dict(memos[1]).not_run


def test_duplicate_memo_is_not_doubled(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    eng.execute(_reply(_a(1, memo="same"), _a(2, memo="same")))
    assert [m.text for m in eng.memos] == ["same"]


def test_actions_refused_by_the_run_gate_are_not_counted(run_dir):
    eng = engine(run_dir, max_batch=1)
    eng.initial_observation("t")
    eng.execute(_reply(_a(1)))
    eng.request_cancel()
    eng.execute(_reply(_a(2, obs="o:1")))
    assert eng.agent_actions == 1


def test_transcript_write_errors_counted_and_logged_once(tmp_path, caplog):
    w = TranscriptWriter(tmp_path / "events.jsonl")
    ev = lambda seq, x: Event(seq=seq, run_id="r", t=0.0, type=EventType.WARNING, action_id=None,  # noqa: E731
                              payload={"x": x})
    with caplog.at_level("WARNING", logger="point_cloud_skill.runtime"):
        for i, x in enumerate([1, float("nan"), float("inf"), 2]):
            w(ev(i, x))
    w.close()
    assert w.errors == 2 and len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
    assert sum("not written" in r.getMessage() for r in caplog.records) == 1


def test_engine_run_json_counts_transcript_errors(run_dir):
    eng = engine(run_dir, max_batch=1)
    eng.initial_observation("t")
    eng.emit(EventType.WARNING, {"x": float("nan")})
    eng.close()
    run = json.loads((run_dir / "run.json").read_text())
    assert run["transcript_errors"] == 1
