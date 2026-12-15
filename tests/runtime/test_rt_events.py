"""Event bus ordering, lossy subscribers, transcript, replay and determinism."""

from __future__ import annotations

import threading

from rt_helpers import Actor, EventLog, engine

from point_cloud_skill.contracts import EventType
from point_cloud_skill.runtime import EventBus, RunReader
from point_cloud_skill.runtime.fakes import make_fake_engine


def _episode(eng):
    """A scripted fake episode exercising most event types; returns the observations."""
    a = Actor(eng)
    obs = [eng.initial_observation("find the red box")]
    obs.append(a.run("view.preset", {"preset": "top"}))
    rid = str(obs[-1].images[0].render_id)
    obs.append(a.run("select.pick", {"render_id": rid, "pixel": [320, 239]}, memo="seed"))
    obs.append(eng.execute("not json", actor="agent"))
    obs.append(a.run("select.save", {"source": "prev:1", "name": "box"}))
    eng.inject_human("look at the floor")
    obs.append(a.run("edit.delete", {"handle": "sel:1"}))
    obs.append(a.run("select.pick", {"render_id": rid, "pixel": [320, 239]}))  # stale render
    obs.append(a.run("view.preset", {"preset": "front"}))
    obs.append(a.run("answer.final", {"answer": "gone", "grounding": [{"handle": "sel:1", "role": "target"}],
                                      "confidence": 0.3, "limitations": "deleted"}))
    return obs


def test_seq_order_with_nested_and_cross_thread_emits():
    bus = EventBus("r", clock=lambda: 0.0)
    seen_a, seen_b = [], []

    def a(ev):
        seen_a.append(ev.seq)
        if ev.payload.get("nest"):
            bus.emit("warning", {"from": "nested"})

    bus.subscribe(a)
    bus.subscribe(lambda ev: seen_b.append(ev.seq))
    bus.emit("warning", {"nest": True})
    threads = [threading.Thread(target=lambda: [bus.emit("warning") for _ in range(50)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bus.flush()
    assert seen_a == seen_b == list(range(202))
    assert [e.seq for e in bus.events_since(200)] == [200, 201]


def test_lossy_subscriber_gets_events_and_coalesces_renders():
    bus = EventBus("r", clock=lambda: 0.0)
    got, gate = [], threading.Event()

    def slow(ev):
        gate.wait(2)
        got.append(ev)

    bus.subscribe(slow, lossless=False, maxlen=4)
    bus.emit("run_started")              # taken by the worker immediately, which then blocks on the gate
    for i in range(6):
        bus.emit("render", {"i": i})
    bus.emit("observation")
    gate.set()
    assert bus.flush()
    types = [e.type for e in got]
    assert types[0] == EventType.RUN_STARTED and types[-1] == EventType.OBSERVATION and len(got) <= 5
    seqs = [e.seq for e in got]
    assert seqs == sorted(seqs)
    bus.close()


def test_transcript_replays_to_identical_event_sequence(run_dir):
    eng = engine(run_dir, approval="approve")
    log = EventLog(eng)
    obs = _episode(eng)
    eng.close()
    reader = RunReader(run_dir)
    replayed = list(reader.events())
    assert [e.to_dict() for e in replayed] == [e.to_dict() for e in log.events]
    seqs = [e.seq for e in replayed]
    assert seqs == list(range(len(seqs))) and len(seqs) > 30
    assert [o.to_dict() for o in reader.observations()] == [o.to_dict() for o in obs]
    types = {e.type.value for e in replayed}
    assert {"run_started", "run_state", "action_proposed", "action_rejected", "action_started", "action_completed",
            "approval_requested", "approval_resolved", "observation", "render", "view_changed", "artifact",
            "human_input", "run_finished"} <= types
    images = list(reader.images())
    assert images and all(i.path.exists() for i in images)
    assert reader.outcome()["outcome"] == "answer" and reader.manifest["outcome"]["outcome"] == "answer"
    rec = reader.renders()["r:2"]
    assert reader.image_path("r:2", "clean").exists() and rec.scene_rev == 0
    # every render event carries the full record and its files
    for e in reader.events_of("render"):
        assert e.payload["record"]["render_id"] and all((run_dir / p).exists() for p in e.payload["paths"].values())


def test_view_changed_payload(run_dir):
    eng = engine(run_dir)
    log = EventLog(eng)
    eng.initial_observation("t")
    Actor(eng).run("view.preset", {"preset": "front"})
    vc = log.of("view_changed")
    assert len(vc) == 2 and set(vc[-1].payload) == {"camera", "crop", "cutaway", "proposal_set", "scene_rev"}


def test_same_episode_twice_gives_identical_transcripts(run_dir):
    for name in ("a", "b"):
        eng = make_fake_engine(run_dir / name, edit=True, approval="approve")
        _episode(eng)
        eng.close()
    ta = (run_dir / "a" / "events.jsonl").read_text()
    tb = (run_dir / "b" / "events.jsonl").read_text()
    assert ta == tb
    for png in sorted((run_dir / "a" / "renders").glob("*.png")):
        assert png.read_bytes() == (run_dir / "b" / "renders" / png.name).read_bytes()


def test_truncated_last_line_is_ignored(run_dir):
    eng = engine(run_dir)
    eng.initial_observation("t")
    eng.close()
    n = len(list(RunReader(run_dir).events()))
    with open(run_dir / "events.jsonl", "a") as f:
        f.write('{"seq": 999, "run_id"')
    assert len(list(RunReader(run_dir).events())) == n
