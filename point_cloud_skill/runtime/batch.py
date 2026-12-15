"""Action batches: defaults, kept free of heavy imports. The parser is
:func:`point_cloud_skill.runtime.protocol.parse_reply`; execution is ``Engine.execute``.

There is no batch-size limit: a reply may hold any number of actions (``max_batch`` None). An explicit int cap is
still accepted by the parser and the engine for callers that want one.
"""

#: The engine constructor's default: no limit on the number of actions in one reply.
ENGINE_MAX_BATCH: int | None = None
#: Kept for callers that name a front-end default; the same as the engine's (no limit).
FRONT_END_MAX_BATCH: int | None = None
#: Images per observation answering a batch: None, no cap (every attachment of every action is
#: shown, identical render+variant pairs once). An int caps it for callers that want one.
DEFAULT_MAX_BATCH_IMAGES: int | None = None
#: Prompt option flag (``@if opt:batch``) for prompt templates that document batches.
BATCH_OPTION = "batch"


def duplicate_of(envs: list) -> list:
    """For each envelope of one reply, the 1-based position of the first earlier envelope with the same tool and args
    (an exact duplicate, run once), else None."""
    from point_cloud_skill.contracts import canonical_json

    first: dict[str, int] = {}
    out: list = []
    for i, env in enumerate(envs, 1):
        key = canonical_json({"tool": env.tool, "args": env.args})
        out.append(first.get(key))
        first.setdefault(key, i)
    return out


def check_max_batch(n: object) -> int | None:
    """``n`` as None (no limit) or an int >= 1; raises ValueError otherwise."""
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"max_batch must be None (no limit) or an int >= 1, got {n!r}")
    return n


__all__ = ["BATCH_OPTION", "DEFAULT_MAX_BATCH_IMAGES", "ENGINE_MAX_BATCH", "FRONT_END_MAX_BATCH", "check_max_batch",
           "duplicate_of"]
