"""Approval policies and tokens for destructive commands.

A token binds ``payload_hash + expected_rev`` and also records ``membership_rev``. It is void once either
revision changes (any intervening commit, human or agent), once resolved, or once its wait timed out.

Policies decide immediately (:class:`AutoApprove`, :class:`AutoDeny`) or defer to a human (:class:`AskHuman`):
the engine emits ``approval_requested`` and blocks until ``Engine.resolve_approval(token, approve)`` is called
(from a GUI thread, or synchronously from a lossless event subscriber such as a CLI y/n prompt), until cancel,
or until ``timeout_s`` passes (then the action fails with ``APPROVAL_REQUIRED``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ApprovalToken:
    """Identity of one pending approval. ``token`` is the opaque string front-ends pass back."""

    token: str
    payload_hash: str
    expected_rev: int
    membership_rev: int

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"token": self.token, "payload_hash": self.payload_hash, "expected_rev": self.expected_rev,
                "membership_rev": self.membership_rev}


@dataclass(frozen=True)
class ApprovalRequest:
    """Everything a human needs to decide: the token, the command kind and payload, the tool and action."""

    token: ApprovalToken
    kind: str
    payload: dict[str, Any]
    tool: str | None
    action_id: str | None
    actor: str
    summary: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON form (the ``approval_requested`` event payload)."""
        return {**self.token.to_dict(), "kind": self.kind, "payload": self.payload, "tool": self.tool,
                "action_id": self.action_id, "actor": self.actor, "summary": self.summary, **self.extra}


class ApprovalPolicy(Protocol):
    """``decide`` returns True (approve), False (deny) or None (ask a human and wait up to ``timeout_s``)."""

    timeout_s: float

    def decide(self, request: ApprovalRequest) -> bool | None: ...


class AutoApprove:
    """Approve every destructive command (scripts, conformance tests). The revision checks still apply."""

    timeout_s = 0.0
    name = "AutoApprove"

    def decide(self, request: ApprovalRequest) -> bool | None:
        """Always True."""
        return True


class AutoDeny:
    """Deny every destructive command (the safe default for unattended agent runs)."""

    timeout_s = 0.0
    name = "AutoDeny"

    def decide(self, request: ApprovalRequest) -> bool | None:
        """Always False."""
        return False


class AskHuman:
    """Wait for ``Engine.resolve_approval`` for at most ``timeout_s`` seconds (default 300)."""

    name = "AskHuman"

    def __init__(self, timeout_s: float = 300.0) -> None:
        self.timeout_s = float(timeout_s)

    def decide(self, request: ApprovalRequest) -> bool | None:
        """Always None (defer)."""
        return None


def policy_name(policy: Any) -> str:
    """Name for the manifest."""
    return getattr(policy, "name", type(policy).__name__)
