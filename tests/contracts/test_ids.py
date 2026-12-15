import pytest

from point_cloud_skill.contracts import ErrorCode, Handle, HandleCounters, HandleError

VALID = ["sel:1", "obj:2", "prev:5", "ps:4", "ps:4/c:12", "r:17", "o:0", "o:9", "sel:1234567"]
MALFORMED = [
    "", "sel", "sel:", ":1", "sel:-1", "sel:01", "sel:1.0", "sel: 1", " sel:1", "sel:1 ", "SEL:1", "sel:0",
    "r:0", "ps:0", "ps:4/c:0", "ps:4/c:", "ps:4/c:01", "ps:4/x:1", "sel:3/c:1", "r:3/c:1", "ps:4/c:1/c:2",
    "a:9", "x:1", "r3", "r-3", "ps:4c:12", "sel:1\n", "sel:١",  # Arabic-Indic digit one
]


@pytest.mark.parametrize("s", VALID)
def test_parse_format_symmetric(s):
    h = Handle.parse(s)
    assert str(h) == s
    assert Handle.parse(str(h)) == h
    assert Handle.from_json(h.to_json()) == h


@pytest.mark.parametrize("s", MALFORMED)
def test_malformed_raises_unknown_handle(s):
    with pytest.raises(HandleError) as ei:
        Handle.parse(s)
    assert ei.value.code == ErrorCode.UNKNOWN_HANDLE


@pytest.mark.parametrize("bad", [None, 3, b"sel:1", ["sel", 1]])
def test_non_string_raises(bad):
    with pytest.raises(HandleError):
        Handle.parse(bad)


def test_constructor_validates():
    assert Handle("ps", 4, "c", 12) == Handle.parse("ps:4/c:12")
    for args in [("sel", 0), ("sel", True), ("zzz", 1), ("ps", 1, "c", None), ("sel", 1, "c", 2), ("ps", 1, "c", 0),
                 ("sel", 1.0)]:
        with pytest.raises(HandleError):
            Handle(*args)


def test_candidate_parent_and_hash_order():
    c = Handle.parse("ps:4/c:12")
    assert c.is_candidate and c.parent == Handle("ps", 4)
    assert Handle.parse("sel:2").parent is None
    assert len({Handle.parse("sel:1"), Handle("sel", 1)}) == 1
    assert sorted([Handle("sel", 10), Handle("sel", 2)]) == [Handle("sel", 2), Handle("sel", 10)]


def test_counters_start_at_one_except_observations():
    c = HandleCounters()
    assert c.peek("sel") == Handle("sel", 1)
    assert [str(c.next("sel")) for _ in range(3)] == ["sel:1", "sel:2", "sel:3"]
    assert str(c.next("o")) == "o:0" and str(c.next("o")) == "o:1"
    assert str(c.next("r")) == "r:1"
    with pytest.raises(HandleError):
        c.next("c")


def test_counters_never_reuse_and_round_trip():
    c = HandleCounters()
    seen = {c.next("prev") for _ in range(50)}
    assert len(seen) == 50
    d = c.to_dict()
    c2 = HandleCounters.from_dict(d)
    assert c2 == c
    assert c2.next("prev") == Handle("prev", 51)
