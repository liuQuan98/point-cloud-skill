"""Small private helpers shared by the contract modules. Not part of the public contract."""

from __future__ import annotations

import math
from typing import Any, Iterable


def is_int(x: object) -> bool:
    """True for Python/NumPy integers, False for bools."""
    import numpy as np

    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def is_number(x: object) -> bool:
    """True for finite-or-not real numbers (int/float, NumPy included), False for bools."""
    import numpy as np

    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def vec(x: Iterable[Any], n: int, what: str) -> tuple[float, ...]:
    """Convert an iterable of ``n`` numbers to a tuple of Python floats; raise ValueError otherwise."""
    t = tuple(x)
    if len(t) != n or not all(is_number(v) for v in t):
        raise ValueError(f"{what} must be {n} numbers, got {x!r}")
    return tuple(float(v) for v in t)


def finite(x: float, what: str) -> float:
    """Return ``float(x)`` if finite, else raise ValueError."""
    if not is_number(x) or not math.isfinite(float(x)):
        raise ValueError(f"{what} must be a finite number, got {x!r}")
    return float(x)


def literal(x: Any, allowed: Iterable[str], what: str) -> str:
    """Return ``x`` if it is one of ``allowed``, else raise ValueError."""
    allowed = tuple(allowed)
    if x not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {x!r}")
    return x


def check_keys(d: dict, required: Iterable[str], optional: Iterable[str], what: str) -> None:
    """Raise ValueError if ``d`` lacks a required key or has a key outside ``required`` + ``optional``."""
    if not isinstance(d, dict):
        raise ValueError(f"{what} must be an object, got {type(d).__name__}")
    required = set(required)
    allowed = required | set(optional)
    missing = required - d.keys()
    unknown = d.keys() - allowed
    if missing or unknown:
        raise ValueError(f"{what}: missing {sorted(missing)}, unknown {sorted(unknown)}")
