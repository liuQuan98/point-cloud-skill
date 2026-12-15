"""Acceptance: 1,000 random mutations of valid actions never crash the engine; every observation is
schema-valid and every error carries a contract error code."""

from __future__ import annotations

import copy
import json
import random

from rt_helpers import Actor, engine

from point_cloud_skill.contracts import ERROR_CODES, Observation

_TOKENS = ['"', "{", "}", "[", "]", ",", ":", "```json\n", "\n```", "sel:1", "r:2", "prev:1", "ps:1/c:1", "o:1",
           "-1", "1e309", "null", "true", "x", " ", "\n", "\\", "é"]
_VALUES = [None, True, -1, 0, 3, 2.5, 1e9, "", "r3", "r:2", "r:99", "sel:1", "sel:0", "prev:1", "ps:1/c:2", "o:0",
           [], [1], [320, 239], [-5, 10**9], {}, {"a": 1}, "x" * 300]


def _mutate_text(rng: random.Random, s: str) -> str:
    chars = list(s)
    for _ in range(rng.randint(1, 3)):
        i = rng.randrange(len(chars) + 1)
        r = rng.random()
        if r < 0.3 and chars:
            del chars[min(i, len(chars) - 1)]
        elif r < 0.7:
            chars.insert(i, rng.choice(_TOKENS))
        elif chars:
            chars[min(i, len(chars) - 1)] = rng.choice(_TOKENS)
    return "".join(chars)


def _mutate_struct(rng: random.Random, d: dict) -> dict:
    d = copy.deepcopy(d)
    target = d if rng.random() < 0.3 or not d["args"] else d["args"]
    r = rng.random()
    keys = list(target)
    if r < 0.25 and keys:
        del target[rng.choice(keys)]
    elif r < 0.6 and keys:
        target[rng.choice(keys)] = rng.choice(_VALUES)
    elif r < 0.8:
        target[rng.choice(["extra", "memo", "radius_px", "focus", "label", "variants"])] = rng.choice(_VALUES)
    else:
        d["tool"] = rng.choice(["view.preset", "select.pick", "select.save", "edit.delete", "edit.undo", "nope",
                                "answer.final"])
    return d


def test_fuzz_1000_mutations(run_dir):
    rng = random.Random(20261111)
    eng = engine(run_dir, approval="approve", repeated_failure_ends_run=False)
    a = Actor(eng)
    eng.initial_observation("fuzz")
    rid = str(a.run("view.preset", {"preset": "top"}).images[0].render_id)
    a.run("select.pick", {"render_id": rid, "pixel": [320, 239]})
    a.run("select.save", {"source": "prev:1", "name": "s"})
    bases = [("view.preset", {"preset": "top", "projection": "ortho"}),
             ("select.pick", {"render_id": rid, "pixel": [320, 239], "radius_px": 2}),
             ("select.save", {"source": "sel:1", "name": "copy"}),
             ("view.preset", {"preset": "left", "focus": "sel:1"})]
    codes: dict[str, int] = {}
    n_ok = 0
    for i in range(1000):
        if eng.state.value != "RUNNING":  # an answer.final mutation may end the run: start a fresh one
            eng.close()
            eng = engine(run_dir / f"r{i}", approval="approve", repeated_failure_ends_run=False)
            a = Actor(eng)
            eng.initial_observation("fuzz")
        tool, args = rng.choice(bases)
        act = a.act(tool, copy.deepcopy(args))
        raw = _mutate_text(rng, json.dumps(act)) if rng.random() < 0.5 else _mutate_struct(rng, act)
        obs = eng.execute(raw, actor="agent")
        assert isinstance(obs, Observation)
        Observation.from_json(obs.to_json())
        if obs.status == "error":
            assert obs.error.code.value in ERROR_CODES
            codes[obs.error.code.value] = codes.get(obs.error.code.value, 0) + 1
        else:
            n_ok += 1
    eng.close()
    assert n_ok > 0
    assert {"INVALID_JSON", "INVALID_ENVELOPE", "INVALID_ARGS", "UNKNOWN_HANDLE"} <= set(codes)
