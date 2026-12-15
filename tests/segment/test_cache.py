"""Stage 1: proposal cache round trip and corruption detection."""

import io
import zipfile

import numpy as np
import pytest
from seg_synth import table_chairs_scene

from point_cloud_skill.segment import ProposalCache, ProposalCacheError, load_npz, propose, propose_all, save_npz


@pytest.fixture(scope="module")
def coarse():
    scene, _ = table_chairs_scene(seed=0)
    return scene, propose(scene, "coarse")


def test_round_trip(run_dir, coarse):
    scene, ps = coarse
    cache = ProposalCache(run_dir / "cache")
    assert cache.get(ps.cache_key) is None
    calls = []

    def fn():
        calls.append(1)
        return ps

    first = cache.get_or_compute(ps.cache_key, fn)
    again = cache.get_or_compute(ps.cache_key, fn)
    assert len(calls) == 1 and first is ps
    assert again == ps and again.membership_hash == ps.membership_hash and again.verify()
    for a, b in zip(again.candidates, ps.candidates):
        assert a == b
    assert again.primary == ps.primary and np.array_equal(again.adjacency, ps.adjacency)
    assert again.params == ps.params and again.info == ps.info
    # propose with a cache stores every scale and then reads it back
    sets = propose_all(scene, cache=cache)
    assert {p.name for p in (run_dir / "cache").glob("*.npz")} == {f"{s.cache_key}.npz" for s in sets.values()}
    assert propose(scene, "fine", cache=cache) == sets["fine"]


def _rewrite(path, **replace):
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(replace)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    path.write_bytes(buf.getvalue())


def test_corruption_detected(run_dir, coarse):
    _, ps = coarse
    cache = ProposalCache(run_dir)
    path = cache.put(ps)
    good = path.read_bytes()

    # a membership changed (valid file, wrong hash)
    with np.load(path) as z:
        ids = z["ids"].copy()
    ids[5] = ids[5] + 1
    _rewrite(path, ids=ids)
    with pytest.raises(ProposalCacheError, match="membership hash"):
        cache.get(ps.cache_key)
    with pytest.raises(ProposalCacheError):
        cache.get_or_compute(ps.cache_key, lambda: ps)          # never silently recomputed

    # a truncated file
    path.write_bytes(good[: len(good) // 2])
    with pytest.raises(ProposalCacheError):
        cache.get(ps.cache_key)

    # flipped bytes inside the zip payload
    bad = bytearray(good)
    for i in range(len(bad) // 3, len(bad) // 3 + 64):
        bad[i] ^= 0xFF
    path.write_bytes(bytes(bad))
    with pytest.raises(ProposalCacheError):
        cache.get(ps.cache_key)

    # edited header (stats) without updating its checksum
    path.write_bytes(good)
    with zipfile.ZipFile(path) as zf:
        assert "meta.npy" in zf.namelist()
    with np.load(path) as z:
        meta = str(z["meta"]).replace('"planarity": ', '"planarity": 1')
    _rewrite(path, meta=np.array(meta))
    with pytest.raises(ProposalCacheError, match="checksum"):
        cache.get(ps.cache_key)

    # a valid file stored under another key
    path.write_bytes(good)
    other = run_dir / ("0" * 64 + ".npz")
    other.write_bytes(good)
    with pytest.raises(ProposalCacheError, match="cache key"):
        cache.get("0" * 64)
    assert cache.get(ps.cache_key) == ps


def test_save_load_files(run_dir, coarse):
    _, ps = coarse
    p = run_dir / "ps_1.npz"
    save_npz(ps, p)
    assert load_npz(p) == ps
    assert not list(run_dir.glob(".tmp_*"))
    with pytest.raises(ValueError):
        ProposalCache(run_dir).path("../escape")


def test_cache_key_depends_on_rgb():
    """Same geometry, different colours -> different cache keys."""
    from types import SimpleNamespace

    from point_cloud_skill.segment.pipeline import rgb_digest

    rgb = np.zeros((4, 3), np.uint8)
    a, b = SimpleNamespace(rgb=rgb), SimpleNamespace(rgb=rgb + 1)
    assert rgb_digest(a) != rgb_digest(b) and rgb_digest(SimpleNamespace(rgb=None)) == "none"
    assert rgb_digest(a) == rgb_digest(SimpleNamespace(rgb=rgb.copy()))


def test_cache_hits_are_memoised_for_uncached_calls(run_dir, monkeypatch):
    """Sets loaded from the on-disk cache serve later calls without a cache in the same process (the cutaway of
    every render asks for the planes without one), so a process that loads them never recomputes."""
    from point_cloud_skill.scene import SceneStore, fixtures
    from point_cloud_skill.segment import ProposalCache, pipeline, propose, propose_all

    st = SceneStore(fixtures.make("boxes3"), seed=0).state
    cache = ProposalCache(run_dir / "proposals")
    first = propose_all(st, cache=cache)                 # computes and stores
    pipeline._MEMO.clear()                               # a new process: nothing in memory
    monkeypatch.setattr(pipeline, "_build_sets", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    again = propose_all(st, cache=cache)                 # loaded from disk
    planes = propose(st, "planes")                       # no cache: served from the memo
    assert set(again) == set(first)
    assert planes.membership_hash == first["planes"].membership_hash and planes.cache_key == first["planes"].cache_key
