"""``storage.*``: the agent manages the session's files (render PNGs, the session's copy of the scan).

The engine only checks the arguments and the render IDs; the files themselves belong to the host (the ``pcs``
session layer), which is handed in as ``ToolEnv.storage``: an object with

- ``delete(renders: list[str], scene_copy: bool, force: bool) -> dict``
- ``regenerate(renders: list[str]) -> dict``

``renders`` are render IDs (``"r:5"``) of renders this session made, in the order given, duplicates removed;
``"all"`` is expanded to every render made so far (ascending). The returned dict is the action's ``result``
verbatim. A hook refuses a request by raising :class:`StorageRefused` (the action then fails with that code and
message and changes nothing); any other exception is an internal error.

Without a hook both tools fail with ``PRECONDITION_FAILED``. Storage actions never change the scene: no command is
committed, ``scene_rev`` stays, ``state_changed`` is false. Render handles stay usable after their files are deleted
(the engine keeps the render records).
"""

from __future__ import annotations

from typing import Any, Protocol

from point_cloud_skill.contracts import ErrorCode, Handle, HandleError, ToolResult
from point_cloud_skill.tools.common import fail

NO_HOOK_MESSAGE = "storage is managed by the pcs session layer, which is not attached to this engine"


class StorageHook(Protocol):
    """What the host supplies as ``ToolEnv.storage``."""

    def delete(self, renders: list[str], scene_copy: bool, force: bool) -> dict[str, Any]: ...

    def regenerate(self, renders: list[str]) -> dict[str, Any]: ...


class StorageRefused(Exception):
    """Raised by a storage hook to refuse a request (e.g. the scan copy's source is missing or differs and ``force``
    is false). ``code``: an error code (default ``PRECONDITION_FAILED``); ``suggested_tools``: tools that would help."""

    def __init__(self, message: str, code: ErrorCode | str = ErrorCode.PRECONDITION_FAILED,
                 suggested_tools: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = ErrorCode(code)
        self.suggested_tools = list(suggested_tools or [])


def _hook(env: Any) -> Any:
    h = getattr(env, "storage", None)
    if h is None:
        raise fail(ErrorCode.PRECONDITION_FAILED, NO_HOOK_MESSAGE, False)
    return h


def _render_ids(value: Any, ctx: Any) -> list[str]:
    """``value`` (a list of ``r:n`` strings or ``"all"``) as known render IDs in order, duplicates removed.
    ``UNKNOWN_HANDLE`` for a render this session never made."""
    known = ctx.render_handles()
    if value == "all":
        return [str(h) for h in known]
    have = set(known)
    out: list[str] = []
    for s in value:
        try:
            h = Handle.parse(s)
        except HandleError as e:  # pragma: no cover  (the schema pattern already checked the form)
            raise fail(ErrorCode.UNKNOWN_HANDLE, str(e)) from None
        if h not in have:
            raise fail(ErrorCode.UNKNOWN_HANDLE, f"unknown render {h} (this session has made "
                                                 f"{len(known)} render{'s' if len(known) != 1 else ''})")
        if str(h) not in out:
            out.append(str(h))
    return out


def _call(fn: Any, *args: Any) -> ToolResult:
    try:
        out = fn(*args)
    except StorageRefused as e:
        raise fail(e.code, e.message, True, e.suggested_tools) from None
    if not isinstance(out, dict):
        raise fail(ErrorCode.INTERNAL, f"storage hook returned {type(out).__name__}, not a dict", False)
    return ToolResult("ok", data=dict(out))


def storage_delete(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``storage.delete``: hand the render IDs (``"all"`` expanded) and the scan-copy request to the host."""
    renders = _render_ids(args["renders"], ctx) if "renders" in args else []
    return _call(_hook(env).delete, renders, bool(args.get("scene_copy", False)), bool(args.get("force", False)))


def storage_regenerate(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``storage.regenerate``: hand the render IDs to the host, which renders them again."""
    renders = _render_ids(args["renders"], ctx)
    return _call(_hook(env).regenerate, renders)


__all__ = ["NO_HOOK_MESSAGE", "StorageHook", "StorageRefused", "storage_delete", "storage_regenerate"]
