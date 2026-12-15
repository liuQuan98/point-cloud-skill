"""Contract types shared by every module: pure dataclasses, enums and Protocols.

The contract version is :data:`CONTRACTS_VERSION` (also the run-format version written to ``run.json``). Changing
anything here requires a version bump. Behaviour belongs to the modules that use these types, not to the types.
"""

from point_cloud_skill.contracts.commands import (
    COMMAND_KINDS,
    DESTRUCTIVE_KINDS,
    Command,
    CommitResult,
    canonical_json,
    payload_hash,
)
from point_cloud_skill.contracts.events import VIEW_CHANGED_KEYS, Event, EventType, RunState
from point_cloud_skill.contracts.geometry import Box, Camera, CoordinateContract, CutawaySpec, PickResult
from point_cloud_skill.contracts.ids import (
    HANDLE_ARG_SCHEMA,
    HANDLE_FORMAT,
    HANDLE_KINDS,
    Handle,
    HandleCounters,
    HandleError,
    is_handle_string,
)
from point_cloud_skill.contracts.records import RenderRecord
from point_cloud_skill.contracts.results import (
    ERROR_CODES,
    BUS_WARNING_CODES,
    WARNING_CODES,
    ArtifactRef,
    ErrorCode,
    ErrorInfo,
    ToolResult,
    ToolSpec,
    ToolWarning,
    WarningCode,
)
from point_cloud_skill.contracts.results import Warning  # noqa: A004
from point_cloud_skill.contracts.scene import ObjectHypothesis, Provenance, SceneState, Selection
from point_cloud_skill.contracts.wire import (
    ACTION_SCHEMA,
    ARGS_FORMAT_CHECKER,
    OBSERVATION_SCHEMA,
    PROTOCOL_VERSION,
    ActionEnvelope,
    Budget,
    ImageRef,
    Ledger,
    LedgerEntry,
    Memo,
    Observation,
    ViewState,
    WireError,
)

CONTRACTS_VERSION = "contracts/0.12"

__all__ = [
    "ACTION_SCHEMA", "ARGS_FORMAT_CHECKER", "COMMAND_KINDS", "CONTRACTS_VERSION", "DESTRUCTIVE_KINDS", "ERROR_CODES", "HANDLE_ARG_SCHEMA", "HANDLE_FORMAT",
    "HANDLE_KINDS",
    "OBSERVATION_SCHEMA", "PROTOCOL_VERSION", "VIEW_CHANGED_KEYS", "WARNING_CODES", "BUS_WARNING_CODES",
    "ActionEnvelope", "ArtifactRef", "Box", "Budget", "Camera", "Command", "CommitResult", "CoordinateContract",
    "CutawaySpec", "ErrorCode", "ErrorInfo", "Event", "EventType", "Handle", "HandleCounters", "HandleError",
    "ImageRef", "Ledger", "LedgerEntry", "Memo", "ObjectHypothesis", "Observation", "PickResult", "Provenance",
    "RenderRecord", "RunState", "SceneState", "Selection", "ToolResult", "ToolSpec", "ToolWarning", "ViewState",
    "Warning", "WarningCode", "WireError", "canonical_json", "is_handle_string", "payload_hash",
]
