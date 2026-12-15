"""Engine events and run states.

The runtime's event bus emits events; the CLI, GUI and transcript writer consume them.
``seq`` is strictly increasing per run. Replay subscribers never execute commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from point_cloud_skill.contracts._util import check_keys, is_int


class EventType(str, Enum):
    """Event types."""

    RUN_STARTED = "run_started"
    RUN_STATE = "run_state"
    LLM_REQUEST = "llm_request"
    LLM_RESPONSE = "llm_response"
    ACTION_PROPOSED = "action_proposed"
    ACTION_REJECTED = "action_rejected"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    ACTION_STARTED = "action_started"
    ACTION_COMPLETED = "action_completed"
    OBSERVATION = "observation"
    RENDER = "render"
    VIEW_CHANGED = "view_changed"
    ARTIFACT = "artifact"
    WARNING = "warning"
    ERROR = "error"
    HUMAN_INPUT = "human_input"
    BUDGET = "budget"
    COMMAND_COMMITTED = "command_committed"  # one event per successful store commit, any actor
    RUN_FINISHED = "run_finished"

    def __str__(self) -> str:
        return self.value


class RunState(str, Enum):
    """Run states. Transition rules belong to the runtime (:mod:`point_cloud_skill.runtime.state`)."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSE_REQUESTED = "PAUSE_REQUESTED"
    PAUSED = "PAUSED"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    CANCELLED = "CANCELLED"
    FINISHED = "FINISHED"
    FAILED = "FAILED"

    def __str__(self) -> str:
        return self.value


#: Keys of a ``view_changed`` payload.
VIEW_CHANGED_KEYS: tuple[str, ...] = ("camera", "crop", "cutaway", "proposal_set", "scene_rev")


@dataclass(frozen=True)
class Event:
    """One bus event. ``t`` is a timestamp in seconds (float); ``action_id`` is None for events not tied to an
    action; ``payload`` is a JSON-serialisable dict whose shape depends on ``type``."""

    seq: int
    run_id: str
    t: float
    type: EventType
    action_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_int(self.seq) or self.seq < 0:
            raise ValueError("Event.seq must be an int >= 0")
        object.__setattr__(self, "type", EventType(self.type))
        object.__setattr__(self, "t", float(self.t))

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """JSON form (one line of ``events.jsonl``)."""
        return {"seq": self.seq, "run_id": self.run_id, "t": self.t, "type": self.type.value,
                "action_id": self.action_id, "payload": self.payload}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("seq", "run_id", "t", "type", "action_id", "payload"), (), "Event")
        return cls(**d)
