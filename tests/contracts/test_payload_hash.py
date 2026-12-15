import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from point_cloud_skill.contracts import Command, canonical_json, payload_hash

REPO = Path(__file__).resolve().parents[2]
PAYLOAD = {"handle": "sel:1", "translate": [0.5, -0.0, 1e-07], "rotate_z_deg": 90.0, "pivot": None,
           "ids": [3, 1, 2], "flag": True, "name": "chäir"}


def test_canonical_form_is_exact():
    s = canonical_json({"kind": "points.transform", "payload": PAYLOAD, "expected_rev": 4})
    assert s == ('{"expected_rev":4,"kind":"points.transform","payload":{"flag":true,"handle":"sel:1",'
                 '"ids":[3,1,2],"name":"ch\\u00e4ir","pivot":null,"rotate_z_deg":90.0,'
                 '"translate":[0.5,-0.0,1e-07]}}')
    assert payload_hash("points.transform", PAYLOAD, 4) == hashlib.sha256(s.encode("ascii")).hexdigest()


def test_key_order_tuple_and_numpy_insensitive():
    shuffled = dict(reversed(list(PAYLOAD.items())))
    numpyish = {**PAYLOAD, "translate": np.array([0.5, -0.0, 1e-07]), "ids": (np.int64(3), 1, np.int32(2)),
                "rotate_z_deg": np.float64(90.0), "flag": np.bool_(True)}
    h = payload_hash("points.transform", PAYLOAD, 4)
    assert payload_hash("points.transform", shuffled, 4) == h
    assert payload_hash("points.transform", numpyish, 4) == h


def test_hash_sensitive_to_every_part():
    h = payload_hash("points.transform", PAYLOAD, 4)
    assert payload_hash("points.transform", PAYLOAD, 5) != h
    assert payload_hash("points.delete", PAYLOAD, 4) != h
    assert payload_hash("points.transform", {**PAYLOAD, "rotate_z_deg": 90}, 4) != h  # int vs float differ
    assert payload_hash("points.transform", {**PAYLOAD, "rotate_z_deg": 90.00000000000001}, 4) != h


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"x": float("inf")}, {1: "a"}, {"x": object()}, {"x": {1, 2}}])
def test_rejects_non_canonical(bad):
    with pytest.raises((TypeError, ValueError)):
        payload_hash("points.transform", bad, 0)


def test_stable_across_processes():
    here = payload_hash("points.transform", PAYLOAD, 4)
    code = ("import json,sys; from point_cloud_skill.contracts import payload_hash; "
            "print(payload_hash('points.transform', json.loads(sys.argv[1]), 4))")
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO)}
        out = subprocess.run([sys.executable, "-c", code, json.dumps(PAYLOAD)], cwd=REPO, env=env,
                             capture_output=True, text=True, check=True)
        assert out.stdout.strip() == here


def test_command_create_and_verify():
    c = Command.create("c:1", "points.transform", PAYLOAD, 4)
    assert c.payload_hash == payload_hash("points.transform", PAYLOAD, 4)
    assert c.destructive
    assert not Command.create("c:2", "selection.create", {}, 0).destructive
    with pytest.raises(ValueError):
        Command("c:1", "points.transform", PAYLOAD, 5, c.payload_hash)
