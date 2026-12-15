"""First-view choices. Kept in a module without heavy imports so the CLI and the
eval runner can read the default at import time."""

#: ``default`` = the task's own initial views; ``composite_a`` / ``composite_b`` = one 2x2 composite image.
FIRST_VIEWS: tuple[str, ...] = ("default", "composite_a", "composite_b")
#: The first view the front ends (pch run/chat, GUI sessions, eval runner) use unless told otherwise: layout A.
#: The engine's own constructor default stays ``"default"``.
FRONT_END_FIRST_VIEW = "composite_a"

__all__ = ["FIRST_VIEWS", "FRONT_END_FIRST_VIEW"]
