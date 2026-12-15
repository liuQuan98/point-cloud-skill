"""Cross-agent test: a real agent (Claude Code, Codex, DeepSeek Harness) picks up the installed skill, runs ``pcs``,
looks at the renders and answers a question with grounding. Opt-in: it needs each agent's CLI and login and it spends
model calls.

Running it::

    PCS_AGENT_TESTS=claude,codex python -m pytest -q tests/agents

Environment variables:

- ``PCS_AGENT_TESTS``: the agents to run, comma or space separated, from ``claude``, ``codex``, ``dsh``. Unset: the
  agent runs skip (the helper tests below always run). An agent whose CLI is not on the PATH skips.
- ``PCS_AGENT_TIMEOUT``: seconds per agent run (default 1200).
- ``PCS_AGENT_MAX_USD``: Claude Code's spending cap per run (``--max-budget-usd``, default 3).
- ``PCS_AGENT_ARGS_CLAUDE`` / ``PCS_AGENT_ARGS_CODEX`` / ``PCS_AGENT_ARGS_DSH``: extra arguments appended to that
  agent's command line (e.g. ``--model ...``).
- ``PCS_AGENT_WORKDIR``: keep the workspaces under this folder (one subfolder per agent) instead of pytest's temporary
  directory, to look at the sessions and the agent's output afterwards.

Each run builds a fresh workspace (outside this repository, so the agent sees only the installed skill): the skill in
``.agents/skills/point-cloud-skill/`` (plus ``.claude/skills/point-cloud-skill`` as a symlink for Claude Code), and
``bin/pcs``, a wrapper running ``python -m point_cloud_skill`` from this checkout, first on the PATH. The prompt is::

    Use the point-cloud-skill: how many boxes are in the synthetic scene synthetic:boxes3? Ground your answer.

Command lines (run in the workspace; the prompt as the last positional argument or after ``-p``):

- Claude Code: ``claude -p PROMPT --permission-mode dontAsk --allowedTools "Bash(pcs *)" Read
  --max-budget-usd 3 --no-session-persistence --output-format json`` (only ``pcs`` commands and file reads are
  allowed; everything else is refused without asking).
- Codex: ``codex exec --skip-git-repo-check --sandbox workspace-write PROMPT`` (the workspace is a fresh git
  repository; the sandbox allows writes inside it, which is all ``pcs`` needs).
- DeepSeek Harness: ``dsh headless --permission-mode workspace-write --approval-policy never PROMPT`` (one task,
  then exit; the workspace is a fresh git repository and the sandbox allows writes inside it; nothing waits for an
  approval). ``PCS_AGENT_ARGS_DSH`` goes before the prompt, since the words after the options form the task. ``dsh``
  needs Node 24 or newer: with nvm, run ``nvm use 24`` first so that ``dsh`` is on the PATH (else it skips). The
  DeepSeek API key comes from the environment or ``~/.dsh/.env``; the headless profile ignores keys saved in the
  Web UI.

Pass: some session in the workspace's ``.pcs_runs`` was closed by ``answer.final`` after at least two ``pcs act``
calls (the answer's own call included). Whether the agent really opened a PNG cannot be checked from the outside.

Expected cost per agent run: one agent session of roughly 10-30 model turns with a few rendered images (640x478 PNG)
in context, typically a few hundred thousand input tokens in total (mostly cached) and about 1-3 USD on Claude Code
(capped by ``PCS_AGENT_MAX_USD``); Codex and DeepSeek Harness draw a similar amount from their plans. Wall time is
usually 2-10 minutes.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agent_workspace import (AGENTS, PROMPT, SKILL_NAME, SKILL_SRC, agent_command, agent_passed, build_workspace,
                             requested_agents, session_outcomes, skip_reason)


# ---------------------------------------------------------------------------------------------- the agent runs
@pytest.mark.parametrize("agent", AGENTS)
def test_agent_answers_with_the_skill(agent, tmp_path):
    reason = skip_reason(agent)
    if reason:
        pytest.skip(reason)
    keep = os.environ.get("PCS_AGENT_WORKDIR", "").strip()
    root = (Path(keep).expanduser() / agent) if keep else tmp_path / agent
    ws = build_workspace(root, agent)
    cmd = agent_command(agent, PROMPT)
    assert cmd is not None
    timeout = float(os.environ.get("PCS_AGENT_TIMEOUT", "1200"))
    p = subprocess.run(cmd, cwd=ws.root, env=ws.env, capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    (ws.root / "agent_stdout.txt").write_text(p.stdout or "", encoding="utf-8")
    (ws.root / "agent_stderr.txt").write_text(p.stderr or "", encoding="utf-8")
    outcomes = session_outcomes(ws.runs)
    assert agent_passed(ws.runs), (f"{agent} exit {p.returncode}; sessions: {outcomes}; output in {ws.root}; "
                                   f"last output: {(p.stdout or '')[-1500:]}")


# ---------------------------------------------------------------------------------------------- the helpers (always run)
def _pcs(ws, *args: str, stdin: str = "") -> subprocess.CompletedProcess:
    """``pcs ...`` resolved through the workspace's PATH, as the agent's shell would."""
    import shutil

    exe = shutil.which("pcs", path=ws.env["PATH"])
    assert exe is not None and Path(exe).parent == ws.bin_dir
    return subprocess.run([exe, *args], input=stdin, capture_output=True, text=True, cwd=ws.root, env=ws.env,
                          timeout=600)


@pytest.mark.parametrize("agent", AGENTS)
def test_build_workspace_installs_the_skill(run_dir, agent):
    ws = build_workspace(run_dir / "ws", agent)
    canonical = ws.root / ".agents" / "skills" / SKILL_NAME
    assert (canonical / "SKILL.md").read_bytes() == (SKILL_SRC / "SKILL.md").read_bytes()
    src_files = sorted(p.relative_to(SKILL_SRC).as_posix() for p in SKILL_SRC.resolve().rglob("*") if p.is_file())
    assert sorted(p.relative_to(canonical).as_posix() for p in canonical.rglob("*") if p.is_file()) == src_files
    claude_link = ws.root / ".claude" / "skills" / SKILL_NAME
    if agent == "claude":
        assert claude_link.resolve() == canonical.resolve()
        if claude_link.is_symlink():
            assert not Path(os.readlink(claude_link)).is_absolute()     # relative: the workspace can move
        assert (claude_link / "SKILL.md").read_text(encoding="utf-8").startswith("---")
    else:
        assert not claude_link.exists()
    import shutil

    assert (ws.root / ".git").is_dir() == (agent in ("codex", "dsh") and shutil.which("git") is not None)
    assert ws.env["PATH"].split(os.pathsep)[0] == str(ws.bin_dir)
    assert not any(k.startswith("PCS_") for k in ws.env)
    with pytest.raises(FileExistsError):
        build_workspace(ws.root, agent)


def test_wrapper_runs_pcs_and_outcome_check(run_dir):
    ws = build_workspace(run_dir / "ws", "claude")
    r = _pcs(ws, "--version")
    assert r.returncode == 0 and r.stdout.startswith("pcs "), r.stderr
    r = _pcs(ws, "start", "--dataset", "synthetic", "--scene", "boxes3")
    assert r.returncode == 0, r.stderr
    import json

    sid = json.loads(r.stdout)["session"]
    assert session_outcomes(ws.runs)[0].act_calls == 0 and not agent_passed(ws.runs)
    r = _pcs(ws, "act", sid, stdin='{"tool": "view.preset", "args": {"preset": "top"}}\n')
    assert r.returncode == 0, r.stderr
    assert not agent_passed(ws.runs)                                     # looked, but no answer yet
    answer = {"tool": "answer.final", "args": {"answer": "3", "grounding": [], "confidence": 0.5,
                                               "limitations": "helper test"}}
    r = _pcs(ws, "act", sid, stdin=json.dumps(answer) + "\n")
    assert r.returncode == 0, r.stderr
    [o] = session_outcomes(ws.runs)
    assert (o.session, o.status, o.act_calls, o.answered) == (sid, "finished", 2, True) and agent_passed(ws.runs)
    # an answer without looking first is not enough
    sid2 = json.loads(_pcs(ws, "start", "--dataset", "synthetic", "--scene", "boxes3").stdout)["session"]
    _pcs(ws, "act", sid2, stdin=json.dumps(answer) + "\n")
    assert {x.session: x.act_calls for x in session_outcomes(ws.runs)}[sid2] == 1
    assert not agent_passed(run_dir / "nowhere")


def test_agent_selection_and_skip_reasons():
    assert requested_agents({}) == []
    assert requested_agents({"PCS_AGENT_TESTS": "Claude, codex dsh"}) == ["claude", "codex", "dsh"]
    env = {"PCS_AGENT_TESTS": "claude,codex,dsh"}
    found = lambda name: f"/usr/bin/{name}"  # noqa: E731
    assert skip_reason("claude", {}, which=found).startswith("claude not listed")
    assert skip_reason("claude", env, which=found) is None
    assert "not found on PATH" in skip_reason("codex", env, which=lambda name: None)
    assert skip_reason("dsh", env, which=found) is None
    assert "dsh CLI not found on PATH" in skip_reason("dsh", env, which=lambda name: None)


def test_agent_command_lines():
    claude = agent_command("claude", "Q", env={"PCS_AGENT_MAX_USD": "1.5", "PCS_AGENT_ARGS_CLAUDE": "--model x"})
    assert claude[:3] == ["claude", "-p", "Q"] and claude[-2:] == ["--model", "x"]
    assert claude[claude.index("--max-budget-usd") + 1] == "1.5" and "Bash(pcs *)" in claude
    assert "--dangerously-skip-permissions" not in claude
    codex = agent_command("codex", "Q", env={})
    assert codex[:2] == ["codex", "exec"] and codex[-1] == "Q" and "workspace-write" in codex
    dsh = agent_command("dsh", "Q", env={"PCS_AGENT_ARGS_DSH": "--json"})
    assert dsh[:2] == ["dsh", "headless"] and dsh[-2:] == ["--json", "Q"] and "workspace-write" in dsh
    assert dsh[dsh.index("--approval-policy") + 1] == "never"
    with pytest.raises(ValueError):
        agent_command("gemini", "Q", env={})
