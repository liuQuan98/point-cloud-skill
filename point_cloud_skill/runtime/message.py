"""Message API: drive an :class:`~point_cloud_skill.runtime.engine.Engine` with JSON-serialisable requests, in-process
or in a subprocess over a ``multiprocessing`` pipe (for the GUI).

Request ``{"op": <name>, ...}`` -> response ``{"ok": true, ...}`` or ``{"ok": false, "error": {"type", "message"}}``.

======================  ==========================================  ==========================================
op                      request fields                              response fields
======================  ==========================================  ==========================================
``initial_observation`` ``task``                                    ``observation``
``execute``             ``action`` (str or dict), ``actor``          ``observation``
``inject_human``        ``text``, ``hint`` (``{point_ids, view_record}`` or null)  ``entry``
``unsolicited``                                                     ``observation``
``request_pause``                                                   ``state``
``resume``                                                          ``state``
``request_cancel``                                                  ``state``
``resolve_approval``    ``token``, ``approve``                      ``accepted``
``finish``              ``outcome``, ``reason``                     ``state``
``state``                                                           ``state``, ``scene_rev``, ``pending_approvals``
``ledger``                                                          ``ledger``
``events``              ``since`` (seq, default 0)                  ``events`` (list of event dicts)
``specs``                                                           ``specs`` (list of ToolSpec dicts)
``close``                                                           (the server loop exits)
======================  ==========================================  ==========================================
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from typing import Any, Callable

from point_cloud_skill.contracts import Observation
from point_cloud_skill.runtime.context import Hint


def handle(engine: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Execute one message-API request against ``engine``. Never raises; errors become ``{"ok": false}``."""
    try:
        op = request.get("op")
        if op == "initial_observation":
            return {"ok": True, "observation": engine.initial_observation(request.get("task", "")).to_dict()}
        if op == "execute":
            obs = engine.execute(request["action"], actor=request.get("actor", "agent"))
            return {"ok": True, "observation": obs.to_dict()}
        if op == "inject_human":
            h = request.get("hint")
            hint = None if h is None else Hint(point_ids=h["point_ids"], view_record=h.get("view_record", {}))
            return {"ok": True, "entry": engine.inject_human(request["text"], hint)}
        if op == "unsolicited":
            return {"ok": True, "observation": engine.unsolicited_observation().to_dict()}
        if op in ("request_pause", "resume", "request_cancel"):
            return {"ok": True, "state": getattr(engine, op)().value}
        if op == "resolve_approval":
            return {"ok": True, "accepted": engine.resolve_approval(request["token"], bool(request["approve"]))}
        if op == "finish":
            return {"ok": True, "state": engine.finish(request.get("outcome", "no_answer"),
                                                       request.get("reason", "")).value}
        if op == "state":
            return {"ok": True, "state": engine.state.value, "scene_rev": engine.store.state.rev,
                    "pending_approvals": engine.pending_approvals}
        if op == "ledger":
            return {"ok": True, "ledger": engine.ledger.to_dict()}
        if op == "events":
            return {"ok": True, "events": [e.to_dict() for e in engine.bus.events_since(int(request.get("since", 0)))]}
        if op == "specs":
            return {"ok": True, "specs": [s.to_dict() for _, s in sorted(engine.specs.items())]}
        return {"ok": False, "error": {"type": "UnknownOp", "message": f"unknown op {op!r}"}}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": {"type": type(e).__name__, "message": str(e),
                                       "traceback": traceback.format_exc(limit=6)}}


def serve(conn: Any, factory: Callable[..., Any], kwargs: dict[str, Any]) -> None:
    """Subprocess entry point: build the engine with ``factory(**kwargs)`` and answer requests on ``conn``
    until ``{"op": "close"}`` or EOF. ``factory`` must be importable (picklable) for the spawn start method."""
    engine = factory(**kwargs)
    try:
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            if req.get("op") == "close":
                conn.send({"ok": True})
                break
            conn.send(handle(engine, req))
    finally:
        try:
            engine.close()
        finally:
            conn.close()


class EngineClient:
    """Client side of :func:`serve`, running the engine in a subprocess.

    ``EngineClient.spawn(factory, **kwargs)`` starts the process (``spawn`` start method, so the engine never
    inherits GUI threads). :meth:`request` sends one message; the helpers return ``Observation`` objects.
    """

    def __init__(self, conn: Any, process: Any) -> None:
        self._conn = conn
        self.process = process

    @classmethod
    def spawn(cls, factory: Callable[..., Any], **kwargs: Any) -> "EngineClient":
        """Start a subprocess serving ``factory(**kwargs)``."""
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        p = ctx.Process(target=serve, args=(child, factory, kwargs), daemon=True)
        p.start()
        child.close()
        return cls(parent, p)

    def request(self, req: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
        """Send ``req`` and wait for the response (raises TimeoutError)."""
        self._conn.send(req)
        if not self._conn.poll(timeout):
            raise TimeoutError(f"no response to {req.get('op')!r} within {timeout} s")
        return self._conn.recv()

    def _obs(self, resp: dict[str, Any]) -> Observation:
        if not resp.get("ok"):
            raise RuntimeError(f"engine error: {resp.get('error')}")
        return Observation.from_json(resp["observation"])

    def initial_observation(self, task: str = "") -> Observation:
        """Remote :meth:`Engine.initial_observation`."""
        return self._obs(self.request({"op": "initial_observation", "task": task}))

    def execute(self, action: str | dict[str, Any], actor: str = "agent") -> Observation:
        """Remote :meth:`Engine.execute`."""
        return self._obs(self.request({"op": "execute", "action": action, "actor": actor}))

    def close(self, timeout: float = 10.0) -> None:
        """Ask the server to exit and join the process."""
        try:
            self.request({"op": "close"}, timeout=timeout)
        except (OSError, EOFError, TimeoutError):
            pass
        self.process.join(timeout)
        if self.process.is_alive():  # pragma: no cover
            self.process.terminate()
        self._conn.close()
