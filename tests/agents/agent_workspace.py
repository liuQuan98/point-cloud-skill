"""Helpers of the cross-agent test: a throwaway workspace with the skill installed and a ``pcs`` command on the PATH,
the command line of each agent CLI, and the check of what the agent left in ``.pcs_runs``.

:func:`build_workspace` installs the skill the way a user does: the canonical copy in ``.agents/skills/
point-cloud-skill/`` (read by Codex and DeepSeek Harness) and, for Claude Code, ``.claude/skills/point-cloud-skill`` as
a relative symlink to it (a copy where symlinks are not available). ``pcs`` is a small wrapper script in ``bin/`` that
runs ``python -m point_cloud_skill`` with this checkout on ``PYTHONPATH``, so nothing needs to be pip-installed.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKILL_NAME = "point-cloud-skill"
SKILL_SRC = REPO / ".agents" / "skills" / SKILL_NAME
AGENTS = ("claude", "codex", "dsh")
#: Environment variable listing the agents to test, e.g. ``claude,codex``.
AGENTS_ENV = "PCS_AGENT_TESTS"
PROMPT = ("Use the point-cloud-skill: how many boxes are in the synthetic scene synthetic:boxes3? "
          "Ground your answer.")


@dataclass
class Workspace:
    root: Path
    bin_dir: Path
    env: dict[str, str]

    @property
    def runs(self) -> Path:
        return self.root / ".pcs_runs"


def _wrapper(bin_dir: Path, python: str, repo: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        p = bin_dir / "pcs.cmd"
        p.write_text(f'@echo off\r\nset "PYTHONPATH={repo};%PYTHONPATH%"\r\n"{python}" -m point_cloud_skill %*\r\n',
                     encoding="utf-8")
        return p
    p = bin_dir / "pcs"
    p.write_text("#!/bin/sh\n"
                 f"PYTHONPATH={shlex.quote(str(repo))}${{PYTHONPATH:+:$PYTHONPATH}}\n"
                 ": \"${EGL_PLATFORM:=surfaceless}\"\n"
                 "export PYTHONPATH EGL_PLATFORM\n"
                 f"exec {shlex.quote(python)} -m point_cloud_skill \"$@\"\n", encoding="utf-8")
    p.chmod(0o755)
    return p


def build_workspace(root: Path, agent: str, *, skill_src: Path = SKILL_SRC, repo: Path = REPO,
                    python: str = sys.executable, git_init: bool | None = None) -> Workspace:
    """A fresh workspace in ``root`` for ``agent``: the skill installed, ``bin/pcs``, and the environment to run the
    agent in (``PATH`` with ``bin/`` first, no ``PCS_*`` variables). Codex and DeepSeek Harness workspaces are made git
    repositories (``git_init``, when git is available) since those tools treat the repository root as the project."""
    if agent not in AGENTS:
        raise ValueError(f"unknown agent {agent!r}; one of {', '.join(AGENTS)}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    canonical = root / ".agents" / "skills" / SKILL_NAME
    if canonical.exists():
        raise FileExistsError(f"{canonical} exists; build_workspace wants a fresh folder")
    canonical.parent.mkdir(parents=True)
    shutil.copytree(Path(skill_src).resolve(), canonical)
    if agent == "claude":
        link = root / ".claude" / "skills" / SKILL_NAME
        link.parent.mkdir(parents=True)
        try:
            link.symlink_to(Path("..") / ".." / ".agents" / "skills" / SKILL_NAME, target_is_directory=True)
        except OSError:                                    # no symlinks (e.g. Windows without Developer Mode)
            shutil.copytree(canonical, link)
    bin_dir = root / "bin"
    _wrapper(bin_dir, python, Path(repo).resolve())
    env = {k: v for k, v in os.environ.items() if not k.startswith("PCS_")}
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env.setdefault("EGL_PLATFORM", "surfaceless")
    if git_init is None:
        git_init = agent in ("codex", "dsh")
    if git_init and shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
    return Workspace(root, bin_dir, env)


# ---------------------------------------------------------------------------------------------- agent command lines
def agent_command(agent: str, prompt: str = PROMPT, env: dict[str, str] | None = None) -> list[str] | None:
    """The non-interactive command line of ``agent`` (None when not defined). ``PCS_AGENT_ARGS_<AGENT>`` (e.g.
    ``PCS_AGENT_ARGS_CLAUDE="--model sonnet"``) appends extra arguments (for DeepSeek Harness, before the prompt)."""
    env = os.environ if env is None else env
    budget = env.get("PCS_AGENT_MAX_USD", "3")
    if agent == "claude":
        cmd = ["claude", "-p", prompt, "--permission-mode", "dontAsk", "--allowedTools", "Bash(pcs *)", "Read",
               "--max-budget-usd", budget, "--no-session-persistence", "--output-format", "json"]
    elif agent == "codex":
        cmd = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "workspace-write", prompt]
    elif agent == "dsh":
        # The headless profile answers one task and exits. Its words after the options are joined into the task, so
        # the extra arguments go before the prompt. Approval "never": nothing can wait for an answer here; the
        # workspace-write sandbox still applies.
        extra = shlex.split(env.get("PCS_AGENT_ARGS_DSH", ""))
        return ["dsh", "headless", "--permission-mode", "workspace-write", "--approval-policy", "never", *extra,
                prompt]
    else:
        raise ValueError(f"unknown agent {agent!r}")
    return cmd + shlex.split(env.get(f"PCS_AGENT_ARGS_{agent.upper()}", ""))


def requested_agents(env: dict[str, str] | None = None) -> list[str]:
    """The agents listed in ``PCS_AGENT_TESTS`` (comma or space separated, case-insensitive; unknown names kept so
    the caller can report them)."""
    env = os.environ if env is None else env
    raw = env.get(AGENTS_ENV, "").replace(",", " ").split()
    return [a.strip().lower() for a in raw if a.strip()]


def skip_reason(agent: str, env: dict[str, str] | None = None, which=shutil.which) -> str | None:
    """Why the cross-agent test of ``agent`` does not run, or None when it runs."""
    if agent not in requested_agents(env):
        return f"{agent} not listed in {AGENTS_ENV}"
    cmd = agent_command(agent, env=env)
    if cmd is None:
        return f"no command line defined for {agent} yet (see agent_workspace.agent_command)"
    if which(cmd[0]) is None:
        return f"{cmd[0]} CLI not found on PATH"
    return None


# ---------------------------------------------------------------------------------------------- outcome
@dataclass
class SessionOutcome:
    session: str
    status: str
    act_calls: int
    answered: bool


def session_outcomes(runs: Path) -> list[SessionOutcome]:
    """What each session in ``runs`` holds: its status, the number of ``pcs act`` calls that reached the engine, and
    whether one of them was an ``answer.final`` that closed the session."""
    out = []
    if not Path(runs).is_dir():
        return out
    for sdir in sorted(p for p in Path(runs).iterdir() if (p / "session.json").is_file()):
        try:
            status = json.loads((sdir / "state.json").read_text(encoding="utf-8")).get("status", "?")
        except (OSError, ValueError):
            status = "?"
        calls = []
        if (sdir / "calls.jsonl").is_file():
            for line in (sdir / "calls.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        calls.append(json.loads(line))
                    except ValueError:
                        pass
        answered = status == "finished" and any(a.get("tool") == "answer.final" for c in calls
                                                for a in c.get("actions") or [])
        out.append(SessionOutcome(sdir.name, status, len(calls), answered))
    return out


def agent_passed(runs: Path, min_act_calls: int = 2) -> bool:
    """True when a session was answered with ``answer.final`` after at least ``min_act_calls`` ``pcs act`` calls
    (the answer's own call included)."""
    return any(o.answered and o.act_calls >= min_act_calls for o in session_outcomes(runs))


__all__ = ["AGENTS", "AGENTS_ENV", "PROMPT", "SKILL_NAME", "SKILL_SRC", "SessionOutcome", "Workspace",
           "agent_command", "agent_passed", "build_workspace", "requested_agents", "session_outcomes", "skip_reason"]
