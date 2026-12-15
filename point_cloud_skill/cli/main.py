"""The ``pcs`` command: one-shot, non-interactive calls on point-cloud sessions.

::

    pcs start --file cloud.ply
    pcs start --dataset scannet --root PATH --scene scene0011_00 [--bench B --questions FOLDER --idx N]
    pcs act S            < actions (one JSON object per line on stdin)
    pcs show S | pcs end S | pcs gif S [--steps-per-file 20] [--out DIR]
    pcs sessions | pcs check
    pcs questions --bench B --questions FOLDER --scene SCENE
    pcs scenes --dataset D --root PATH

Observations go to stdout as one JSON object per line; problems that never reached the engine go to stderr as one
line. Exit codes: :mod:`point_cloud_skill.session.errors`. ``PCS_DEBUG=1`` prints tracebacks of internal errors.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from typing import Any

from point_cloud_skill.session.errors import EXIT_ENV, EXIT_INTERNAL, EXIT_OK, InputError, PcsError

COMMANDS = ("start", "act", "show", "end", "gif", "sessions", "check", "questions", "scenes")


class _Parser(argparse.ArgumentParser):
    """argparse with usage errors as exit 1 (bad input)."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise InputError(f"{self.prog}: {message} (see {self.prog} --help)")


def build_parser() -> argparse.ArgumentParser:
    from point_cloud_skill import __version__
    from point_cloud_skill.questions import BENCHES
    from point_cloud_skill.session.api import DATASETS

    ap = _Parser(prog="pcs", description="Work on 3D point clouds through rendered views (point-cloud-skill).")
    ap.add_argument("--version", action="version", version=f"pcs {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="{" + ",".join(COMMANDS) + "}", parser_class=_Parser)

    p = sub.add_parser("start", help="open a session on one scene and print o:0 (the 2x2 overview)")
    p.add_argument("--file", help="your own point cloud: a PLY file (x, y, z in metres, +Z up; optional red, green, "
                                  "blue)")
    p.add_argument("--dataset", choices=DATASETS, help="a dataset scene (with --root and --scene)")
    p.add_argument("--root", help="your copy of the dataset (scannet: the folder holding the sceneXXXX_XX folders)")
    p.add_argument("--scene", help="the scene id, e.g. scene0011_00, Area_5/office_19, table_chairs")
    p.add_argument("--bench", choices=BENCHES, help="read a benchmark question as the task (ScanNet only)")
    p.add_argument("--questions", help="your download folder of that benchmark")
    p.add_argument("--idx", type=int, help="which of the scene's questions, counting from 0 in file order")

    p = sub.add_parser("act", help="run actions read from stdin (one JSON object per line) in session S")
    p.add_argument("session")
    p = sub.add_parser("show", help="print the live handles, renders and memos of session S")
    p.add_argument("session")
    p = sub.add_parser("end", help="close session S without an answer (deletes nothing)")
    p.add_argument("session")
    p = sub.add_parser("gif", help="write session S as GIF files for people")
    p.add_argument("session")
    p.add_argument("--steps-per-file", type=int, default=20, help="observations per GIF file (default 20)")
    p.add_argument("--out", help="output folder (default: the session's gif/ folder)")
    p.add_argument("--backend", choices=("o3d", "cpu"), default="o3d", help=argparse.SUPPRESS)
    sub.add_parser("sessions", help="list the sessions in the runs folder (never deletes)")
    sub.add_parser("check", help="check the renderer, Open3D, the runs folder and the Mask3D setup")
    p = sub.add_parser("questions", help="list a scene's benchmark questions with their idx")
    p.add_argument("--bench", required=True, choices=BENCHES)
    p.add_argument("--questions", required=True, help="your download folder of that benchmark")
    p.add_argument("--scene", required=True, help="a ScanNet scene id, e.g. scene0011_00")
    p.add_argument("--root", help="the ScanNet scans folder (accepted; not needed for listing)")
    p = sub.add_parser("scenes", help="list the scene ids of a dataset folder")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--root", help="your copy of the dataset (not needed for synthetic)")
    return ap


def _line(obj: Any) -> str:
    from point_cloud_skill.session.output import dumps

    return dumps(obj)


def _read_stdin() -> str:
    """stdin as text: UTF-8 (a byte-order mark, as some shells send, is dropped), else the locale's encoding."""
    buf = getattr(sys.stdin, "buffer", None)
    if buf is None:
        return sys.stdin.read()
    data = buf.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        import locale

        return data.decode(locale.getpreferredencoding(False) or "utf-8", errors="replace")


def _run(args: argparse.Namespace) -> tuple[list[str], int]:
    """Run the command; returns ``(stdout lines, exit code)``."""
    from point_cloud_skill.session import api

    cmd = args.command
    if cmd == "start":
        out, _rec = api.start(file=args.file, dataset=args.dataset, root=args.root, scene=args.scene,
                              bench=args.bench, questions=args.questions, idx=args.idx)
        return [_line(out)], EXIT_OK
    if cmd == "act":
        if sys.stdin is None or sys.stdin.isatty():
            raise InputError("pcs act reads actions from stdin: pipe them in (a heredoc in bash, a here-string in "
                             "PowerShell), one JSON object per line")
        out, code = api.act(args.session, _read_stdin())
        return [_line(out)], code
    if cmd == "show":
        return [_line(api.show(args.session))], EXIT_OK
    if cmd == "end":
        return [_line(api.end(args.session))], EXIT_OK
    if cmd == "gif":
        return [_line(api.gif(args.session, args.steps_per_file, args.out, backend=args.backend))], EXIT_OK
    if cmd == "sessions":
        return [_line(row) for row in api.sessions()], EXIT_OK
    if cmd == "check":
        report, ok = api.check()
        return [_line(report)], EXIT_OK if ok else EXIT_ENV
    if cmd == "questions":
        return [_line(row) for row in api.questions(args.bench, args.questions, args.scene)], EXIT_OK
    if cmd == "scenes":
        return list(api.scenes(args.dataset, args.root)), EXIT_OK
    raise InputError(f"unknown command {cmd!r}")  # pragma: no cover


def main(argv: list[str] | None = None) -> int:
    """Run one ``pcs`` command; returns its exit code."""
    args_list = sys.argv[1:] if argv is None else list(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    debug = os.environ.get("PCS_DEBUG", "").strip() not in ("", "0")
    try:
        ap = build_parser()
        if not args_list:
            ap.print_help()
            return EXIT_OK
        args = ap.parse_args(args_list)
        if args.command is None:
            ap.print_help()
            return EXIT_OK
        from point_cloud_skill.session.api import stdout_to_stderr

        with stdout_to_stderr():   # native libraries' chatter must not reach stdout
            lines, code = _run(args)
        for line in lines:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()
        return code
    except PcsError as e:
        print(f"pcs: {e.message}", file=sys.stderr)
        trace = getattr(e, "trace", None)
        if debug and trace:
            print(trace, file=sys.stderr)
        return e.exit_code
    except KeyboardInterrupt:
        print("pcs: interrupted", file=sys.stderr)
        return EXIT_INTERNAL
    except Exception as e:  # noqa: BLE001  (crash outside a session)
        print(f"pcs: internal error: {type(e).__name__}: {e}", file=sys.stderr)
        if debug:
            traceback.print_exc()
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
