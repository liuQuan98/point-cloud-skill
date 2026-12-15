"""Execution engine shared by manual mode and the agent: validation, dispatch, approvals, cancellation,
observation building, event bus, transcript and artifacts.

Main entry points: :class:`Engine`, :class:`ToolContext` (what tools receive), the approval policies, the
parser/validator in :mod:`point_cloud_skill.runtime.protocol`, :class:`RunReader` (playback) and the message API in
:mod:`point_cloud_skill.runtime.message`.
"""

from point_cloud_skill.runtime.approval import ApprovalRequest, ApprovalToken, AskHuman, AutoApprove, AutoDeny
from point_cloud_skill.runtime.context import (
    Hint,
    PreviewEntry,
    ProposalCache,
    ProposalSetEntry,
    RenderEntry,
    ToolContext,
)
from point_cloud_skill.runtime.engine import DEFAULT_INITIAL_VIEW, Engine
from point_cloud_skill.runtime.errors import (
    ActionAborted,
    Cancelled,
    EngineError,
    IllegalTransition,
    ProtocolError,
)
from point_cloud_skill.runtime.events import EventBus, TranscriptWriter
from point_cloud_skill.runtime.interfaces import StoreLike, ToolRegistryLike
from point_cloud_skill.runtime.message import EngineClient, handle
from point_cloud_skill.runtime.observe import UNLIMITED_BUDGET, ImagePolicy
from point_cloud_skill.runtime.protocol import ResolveContext, parse_action, validate_action
from point_cloud_skill.runtime.replay import RunReader
from point_cloud_skill.runtime.state import CancelToken, RunStateMachine

__all__ = [
    "DEFAULT_INITIAL_VIEW", "UNLIMITED_BUDGET",
    "ActionAborted", "ApprovalRequest", "ApprovalToken", "AskHuman", "AutoApprove", "AutoDeny", "CancelToken",
    "Cancelled", "Engine", "EngineClient", "EngineError", "EventBus", "Hint", "IllegalTransition", "ImagePolicy",
    "PreviewEntry", "ProposalCache", "ProposalSetEntry", "ProtocolError", "RenderEntry", "ResolveContext",
    "RunReader", "RunStateMachine", "StoreLike", "ToolContext", "ToolRegistryLike", "TranscriptWriter",
    "handle", "parse_action", "validate_action",
]
