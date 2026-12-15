<p align="center">
  <img src="docs/assets/readme_banner.svg" width="100%" alt="point-cloud-skill: let your own coding agent work on a 3D scan the way you would in a 3D viewer">
</p>

<p align="center">
  <a href="#quickstart"><img alt="Quickstart: no key, no download" src="https://img.shields.io/badge/Quickstart-no_key,_no_download-2E7D32?style=flat"></a>
  <a href="#connecting-your-agent"><img alt="Format: Agent Skills" src="https://img.shields.io/badge/format-Agent_Skills-257de0?style=flat"></a>
  <a href="#what-you-can-open"><img alt="Opens: your own PLY files and dataset scenes" src="https://img.shields.io/badge/opens-your_own_PLY-6a4ce2?style=flat"></a>
  <a href="#quickstart"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white"></a>
  <a href="#quickstart"><img alt="Tested on Linux" src="https://img.shields.io/badge/tested_on-Linux-555555?style=flat"></a>
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache_2.0-b31b1b?style=flat"></a>
  <a href="#citation"><img alt="Cite: BibTeX" src="https://img.shields.io/badge/cite-BibTeX-008a17?style=flat"></a>
</p>

<p align="center">
  <b><a href="#quickstart">Quickstart</a></b> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#gallery">Gallery</a> ·
  <a href="#connecting-your-agent">Connect your agent</a> ·
  <a href="#what-you-can-open">What you can open</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#sister-project">Sister project</a> ·
  <a href="#documentation">Documentation</a>
</p>

Give your own coding agent (Claude Code, Codex, ...) a 3D scan and a question. It looks at images of the scan, moves the
camera, picks points, inspects candidate objects and measures, then answers **with the exact points it means**. You
keep talking to your agent as usual, and can turn what it did into a GIF.

![Session GIF written by pcs gif from a recorded session: the scene with the agent's camera path, the image the agent saw, its step-by-step log, its calls and the current tool call](docs/assets/session_scanrefer.gif)

*A real session, recorded with Claude Code on a ScanRefer description: find the desk "between the bed and a black
chair". The red slot is a rejected action: the agent used an argument value that does not exist, read the error and
corrected it. `pcs gif` draws such a **session GIF** offline from the log.*

> 👁️ **It works from images.** `pcs` gives the agent renders, not raw points, as you would see them in a viewer.
>
> 🎯 **It answers in points.** "Which chair?" gets a set of point ids you can check, not just a sentence.
>
> 🔌 **Your agent is the model.** `pcs` has no model client and no API key, and makes no network calls.

**point-cloud-skill or point-cloud-harness?** This skill gives 3D tools to an agent you already use. Its sister project
[point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness) is a complete agent of its own: it calls a model
through an API, shows the run in an Open3D window, and scores models on ten benchmarks. The skill is easier to use
and try; the harness gives stable, comparable benchmark numbers. [Compare them](#sister-project).

### 🧭 Where to start

| I want to... | do this |
|---|---|
| try it with no agent and no download | type the commands of the [Quickstart](#quickstart), step 1 |
| use it from my coding agent | [connect the skill](#connecting-your-agent), then ask your question in the chat |
| ask about my own scan | `pcs start --file cloud.ply` ([what you can open](#what-you-can-open)) |
| see what the agent did | `pcs gif S` ([session GIFs](#session-gifs)), or the [gallery](#gallery) |
| get candidates with class names | set up [Mask3D](#mask3d) (optional; Linux and an NVIDIA GPU) |
| benchmark a model, or watch a run in 3D | use [point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness) |

### 📢 News

- **2026-12** First public version (0.1.0).

<a id="how-it-works"></a>

## ⚙️ How it works

<p align="center">
  <img src="docs/assets/readme_loop.svg" width="100%" alt="The loop: your agent opens images, pipes small JSON actions to pcs, pcs checks and runs them and returns new images and results, until the agent answers with the exact points it means. Below: five of the seven actions of the real session shown above.">
</p>

The project has two parts:

- **The skill** ([.agents/skills/point-cloud-skill/](.agents/skills/point-cloud-skill/SKILL.md)) is an
  [Agent Skills](https://agentskills.io) folder. `SKILL.md` teaches your agent the workflow; `references/` holds one
  file per tool family and worked sessions.
- **The `pcs` command** (the Python package `point_cloud_skill`) does the work on the points. Each call is one-shot: the
  agent pipes in JSON actions, `pcs` writes PNG images and prints one line of JSON, and the agent opens the images.

What follows from that:

- **The point cloud is an environment.** The agent sees the scene only through renders (RGB images, optionally with
  numbered candidate marks, tints, a scale bar and crosshairs). Each action is one JSON object, checked against a
  schema before it runs. Invalid actions are reported back, never silently repaired.
- **Answers are grounded in points.** Picks, candidates and selections become handles (`prev:1`, `ps:2/c:3`, `sel:1`,
  `obj:2`) that can be used in later calls. The final answer names the handles it relies on, so a "which object" answer
  is a set of point ids, not just text.
- **Your scan is never changed.** A session works on its own copy of the file. The edit tools (move, delete, undo)
  change only what the session shows.
- **Everything is logged.** A session folder holds the actions, the results, the images and the answer. The agent can
  pick up a session in a later call, and you can make a GIF of it at any time.
- **The images go where your agent sends them.** `pcs` sends nothing anywhere, but an agent that opens a render passes
  it to its model, like any other file it reads.

<a id="gallery"></a>

## 🎞️ Gallery

Three more recorded sessions, as session GIFs (click one to enlarge it).

<table>
  <tr>
    <td width="33%" align="center"><a href="docs/assets/session_sqa3d.gif"><img src="docs/assets/session_sqa3d.gif" alt="Session GIF: is there another couch to the observer's left? The agent looks from the observer's position, finds a couch and checks the direction"></a></td>
    <td width="33%" align="center"><a href="docs/assets/session_tv_size.gif"><img src="docs/assets/session_tv_size.gif" alt="Session GIF: the size of a wall-mounted TV and its height above the floor"></a></td>
    <td width="33%" align="center"><a href="docs/assets/session_count_chairs.gif"><img src="docs/assets/session_count_chairs.gif" alt="Session GIF: counting the four chairs around a table in a built-in scene"></a></td>
  </tr>
  <tr>
    <td align="center"><b>Answer from where you stand</b><br>"Is there another couch to my left?" (SQA3D)</td>
    <td align="center"><b>Measure</b><br>"How big is the TV, and how high does it hang?"</td>
    <td align="center"><b>Count</b><br>"How many chairs are there?" (built-in scene, no download)</td>
  </tr>
</table>

Worked sessions with every command and its output:
[EXAMPLES.md](.agents/skills/point-cloud-skill/references/EXAMPLES.md).

<a id="quickstart"></a>

## 🚀 Quickstart

Python 3.11 is required (Open3D 0.18 has no wheels for newer versions):

```bash
git clone https://github.com/liuQuan98/point-cloud-skill.git && cd point-cloud-skill
conda create -n pcs python=3.11 -y && conda activate pcs
pip install -r requirements.txt     # the tested versions
pip install .                       # adds the `pcs` command
pcs check                           # checks the renderer, Open3D, the runs folder and the optional Mask3D setup
```

The agent's images come from a CPU renderer, so no GPU or display is needed. `pcs check` prints one JSON object that
says what to fix, if anything. Developed and tested on Linux; Windows has not been tested yet.

**1. Try it by hand, with no agent and no download.** Open a built-in scene, then send two actions and an answer:

```bash
pcs start --dataset synthetic --scene table_chairs      # prints the session id and the path of the first image
S=...                                                   # the session id, such as s-20261215-0746-5ea4
pcs act $S <<'EOF'
{"tool": "view.preset", "args": {"preset": "oblique"}}
{"tool": "candidate.propose", "args": {"scale": "coarse"}}
EOF
pcs act $S <<'EOF'
{"tool": "answer.final", "args": {"answer": "4 chairs", "grounding": [], "confidence": 0.5, "limitations": "typed by hand, no points attached"}}
EOF
pcs gif $S                                              # writes the session as a GIF
```

**2. Let your agent do it.** [Connect the skill](#connecting-your-agent), start your agent from a shell where `pcs`
works, and ask:

> Use the point-cloud-skill: how many chairs are in the synthetic scene table_chairs? Show me which points you mean.

**3. Ask about your own scan:** "How tall is the shelf in `cloud.ply`?" The file must be a PLY in metres with +Z up
([details](#what-you-can-open)).

<a id="connecting-your-agent"></a>

## 🔌 Connecting your agent

Agents look for skills in a folder of the workspace they work in. Link (or copy) the skill folder there:

| agent | skill folder in your workspace |
|---|---|
| Claude Code | `.claude/skills/point-cloud-skill` |
| Codex, DeepSeek Harness | `.agents/skills/point-cloud-skill` |

```bash
cd /path/to/your/workspace
mkdir -p .agents/skills .claude/skills
ln -s /path/to/point-cloud-skill/.agents/skills/point-cloud-skill .agents/skills/point-cloud-skill
ln -s /path/to/point-cloud-skill/.agents/skills/point-cloud-skill .claude/skills/point-cloud-skill
```

Your agent needs two things: a model that can look at images, with a tool that opens local PNG files; and `pcs` on its
`PATH`, so start it from the environment where you installed the package. Inside a clone of this repository the skill
is already in both folders. The sessions shown here were recorded with Claude Code; Codex and DeepSeek Harness have
each been tried on one sample.

<details>
<summary><b>More options</b>: all workspaces at once, Windows</summary>

- **All workspaces at once:** most agents also have a user-level skill folder; your agent's documentation names it. Link
  the same folder there.
- **Windows** (not tested yet): git creates symlinks only with `core.symlinks=true` and Windows Developer Mode.
  Otherwise `.claude/skills/point-cloud-skill` arrives as a small text file that holds the link target. Copy the
  folder instead:

  ```powershell
  Remove-Item .claude\skills\point-cloud-skill
  Copy-Item -Recurse .agents\skills\point-cloud-skill .claude\skills\point-cloud-skill
  ```

  In PowerShell, pipe actions with a here-string (`@' ... '@ | pcs act S`); `SKILL.md` shows both forms.

</details>

<a id="what-you-can-open"></a>

## 📂 What you can open

| scene | command |
|---|---|
| your own scan | `pcs start --file cloud.ply` |
| ScanNet v2 | `pcs start --dataset scannet --root /path/to/scans --scene scene0011_00` |
| S3DIS | `pcs start --dataset s3dis --root /path/to/s3dis --scene Area_5/office_19` |
| Structured3D | `pcs start --dataset structured3d --root /path/to/structured3d --scene val/scene_03000/room_171` |
| built-in samples | `pcs start --dataset synthetic --scene table_chairs` (or `boxes3`) |

Your own file must be a PLY with `x`, `y`, `z` in **metres** and **+Z up**; `red`, `green`, `blue` are optional. Your
agent can convert other formats first (`SKILL.md` tells it how). `pcs scenes --dataset D --root PATH` lists the scenes
of a dataset folder.

<details>
<summary><b>Benchmark questions</b>: start a session on a question of one of ten ScanNet benchmarks</summary>

`pcs` reads the question, its situation and the observer's position from your download of the benchmark, and hands them
to the agent as the task. **It scores nothing** and does not show the reference answer. To grade a model, use
[point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness).

```bash
pcs questions --bench sqa3d --questions /path/to/sqa3d --scene scene0025_00     # lists the questions with their idx
pcs start --dataset scannet --root /path/to/scans --scene scene0025_00 \
    --bench sqa3d --questions /path/to/sqa3d --idx 19
```

| `--bench` | benchmark | file(s) `pcs` reads in the `--questions` folder |
|---|---|---|
| `scanqa` | ScanQA | `ScanQA_v1.0_val.json` |
| `scan2cap` | Scan2Cap | `scan2cap_mask3d_val.json`, `mask3d_inst_seg/<scan>.pt` |
| `sqa3d` | SQA3D | `v1_balanced_questions_test_scannetv2.json`, `v1_balanced_sqa_annotations_test_scannetv2.json` |
| `msqa` | MSQA | `situated_qa_test_pure_txt.json` |
| `real3dqa` | Real-3DQA | `data/test/debiased_test.jsonl` |
| `relspatialqa`, `absspatialqa` | ScanReQA | `Rel_SpatialQA.json`, `Abs_SpatialQA.json` |
| `pope` | 3D-POPE | `scannet_scannet200.zip` |
| `scanrefer` | ScanRefer | `ScanRefer_filtered_val.json` |
| `multi3drefer` | Multi3DRefer | `multi3drefer_val.json` |

Where to download each one:
[docs/DATA.md of point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness/blob/main/docs/DATA.md).

</details>

<a id="commands"></a>

## 🖥️ Commands

Your agent runs these for you; they are handy to know when you look over its shoulder. `S` is a session id.

| command | what it does |
|---|---|
| `pcs start ...` | opens a session on one scene and prints the first observation, with an overview of four views |
| `pcs act S` | runs the actions it reads from stdin, one JSON object per line |
| `pcs show S` | prints what the session has: selections, candidate sets, images, the agent's notes |
| `pcs end S` | closes a session without an answer; deletes nothing |
| `pcs gif S` | writes the session as GIF files, for people |
| `pcs sessions` | lists all sessions in the runs folder |
| `pcs check` | checks the renderer, Open3D, the runs folder and the Mask3D setup |
| `pcs questions ...` | lists the benchmark questions of a scene |
| `pcs scenes ...` | lists the scenes of a dataset folder |

**The agent's tools.** Every session has all 25: move the camera (`view`), propose and inspect candidate objects
(`candidate`), pick and combine points (`select`), measure sizes, heights and distances (`measure`), check spatial
relations (`relation`), edit the session's copy (`edit`), free disk space (`storage`) and answer (`answer`). Arguments
and examples: [references/](.agents/skills/point-cloud-skill/references).

<a id="session-gifs"></a>

**Session GIFs.** `pcs gif S` works on open and closed sessions, also after the images were deleted. It writes 20
steps per file (`--steps-per-file`) and calls no model.

<details>
<summary><b>What a session GIF shows</b></summary>

- **Scene:** the task (with the situation of a situated question) and the scene from above, with the four starting
  views, the agent's camera path, the current view and, for a situated question, the observer. At the end, the points
  the answer is about turn cyan. This panel always shows the scene as it was at the start; edits show in the agent's
  images.
- **Agent:** the time so far (inside `pcs`, and between calls: the agent reading and thinking), the image the agent
  saw, its steps in plain language with its notes, and a table of its actions.
- **Progress:** one slot per call, coloured by the kind of tool, with one stripe per action of a batch; red is a failed
  action.
- **Tool call:** the current action with its arguments and result.

The answer is shown in neutral colours, because `pcs` does not know whether it is right.

</details>

<details>
<summary><b>Details</b>: where files go, exit codes, debugging</summary>

- **Where files go:** the first `pcs start` creates `.pcs_runs/` in the current folder (`PCS_RUNS_DIR` moves it), with a
  `.gitignore` that keeps its contents out of git. Each session folder holds a copy of the scan, the images, one JSON
  file per observation and the log.
- **Disk space:** `pcs` never deletes anything on its own. The agent can delete a session's images and its copy of the
  scan with the `storage` tools, or when it answers; the log stays, and deleted images can be rendered again.
- **Exit codes:** 0 ok, 1 invalid input, 2 an action failed on the scene, 3 unknown or closed session, 4 environment
  problem (run `pcs check`), 5 internal error.
- **Debugging:** `PCS_DEBUG=1` prints the traceback of an internal error.

</details>

<a id="mask3d"></a>

## 🧩 Mask3D candidates (optional)

Without any setup, `candidate.propose` splits the scene by shape and colour. With Mask3D installed, it can also
propose object masks **with predicted class names** (`scale: "mask3d"`), which helps to find "the black chair" or "all
monitors". The desk, couch and TV sessions above use it.

Mask3D needs Linux and an NVIDIA GPU, and runs in its own conda environment. point-cloud-harness builds that
environment; follow
[envs/mask3d/README.md](https://github.com/liuQuan98/point-cloud-harness/blob/main/envs/mask3d/README.md) there, then
point `pcs` at that checkout:

```bash
export PCS_MASK3D_HOME=/path/to/point-cloud-harness
pcs check                           # the "mask3d" entry says whether it is available, and if not, why
```

Masks are computed the first time a scene needs them and kept in `.pcs_runs/cache/mask3d/`. Mask3D is a supervised
model, so its masks and names are predictions to check, not ground truth
([MASK3D.md](point_cloud_skill/segment/MASK3D.md)).

<details>
<summary><b>All Mask3D variables</b></summary>

| variable | meaning |
|---|---|
| `PCS_MASK3D_HOME` | the point-cloud-harness checkout with the Mask3D setup |
| `PCS_MASK3D_ROOT`, `PCS_MASK3D_CKPT_DIR` | the Mask3D source and checkpoint folders, if they are not inside that checkout |
| `PCS_MASK3D_ENV_NAME` | the conda environment (default `pcharness-mask3d`) |
| `PCS_MASK3D_GPU` | the GPU to use (default `0`) |
| `PCS_MASK3D_CACHE` | the folder for computed masks |

</details>

<a id="sister-project"></a>

## 🔗 Sister project: point-cloud-harness

[point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness) is where this project comes from. Both let a
vision-language model work on a 3D scan through images and small JSON actions, with the same renderer and the same tools
to look, select, measure and compare. They differ in who runs the loop:

| | point-cloud-skill (this repository) | point-cloud-harness |
|---|---|---|
| the model | the coding agent you already use | any OpenAI-compatible endpoint, called by the harness |
| you need | an agent that can open images | an API key or a local model server |
| you work in | your agent's chat, with the `pcs` command | an Open3D window or the `pch` command line |
| your own PLY files | yes | no, dataset and built-in scenes only |
| scene edits | run directly, on the session's copy | need your approval |
| request limits | those of your agent | built-in budgets, checked before every request |
| benchmarks | reads the questions, scores nothing | runs and grades ten ScanNet benchmarks, with published results |
| fit for benchmarking | less stable: your agent's context (its instructions, the conversation, other tools) shapes how well it does | made for it: a fixed environment that starts a fresh agent for every item |

**Which one to use.** The skill is the easier one to set up, use and try: install a package, link a folder, ask your
agent. Its weak spot is measurement. The model works inside your agent, so its answers also depend on everything else in
that agent's context: the agent's own instructions, the conversation so far, the other tools and skills it has, and
context compaction in long sessions. The same question can go differently from one session to the next, and from one
agent to another. The harness is a persistent environment outside the model. It gives every benchmark item the same
prompt, the same tools and the same budget, and starts a fresh agent for each item, so its scores can be compared across
runs and models. Use the skill to work on scans; use the harness to benchmark.

The benchmark results in the harness repository were measured with the harness's own agent. They say nothing about how
well your agent does with this skill.

<a id="architecture"></a>

## 🏗️ Architecture

```
        your coding agent: reads SKILL.md, opens the PNG images, decides the next step
              |  JSON actions on stdin                ^  one line of JSON, paths of new images
              v                                       |
        pcs command (cli) --> session layer (session): runs folder, log, files, rebuilding a session
                                        |                                  \
        Engine (runtime): validate actions, run tools, record events        session GIFs (gif)
             |                          |                         |
        tools (tools)            renderer (render)         scene store (scene)
             |                                                    |
        candidates (segment)                        scene readers (data), benchmark questions (questions)
```

**One call.** No process keeps running between calls. `pcs act` locks the session, rebuilds its state by running the
logged actions again, validates and runs the new ones in order, and logs the result. It then prints one observation:
status, results, new handles, warnings and the new images. A failed action stops the rest of its batch, and
`answer.final` must be sent alone. The session ends with `answer.final` or `pcs end`.

<details>
<summary><b>What each package does</b></summary>

| package | what it does |
|---|---|
| `cli` | The `pcs` command. |
| `session` | Sessions in the runs folder: start, act, show, end; rebuilding a session from its log; the `storage` tools; output and exit codes. |
| `runtime` | The engine: parsing and validation of actions, dispatch to tools, observations, the event log. |
| `tools` | The tool schemas and implementations, and the generator of the skill's tool references. |
| `render` | CPU renderer (RGB, depth and point-ID passes), cameras and presets, exact pixel picking, overlays, the four-view overview. |
| `scene` | The single writer of geometry and selections, with revisions and undo; the built-in scenes. |
| `segment` | Candidates from positions and colours (planes, patches, merged parts, region growing), and the optional Mask3D masks. |
| `data` | Scene readers: your PLY, ScanNet, S3DIS, Structured3D, synthetic. Labels are never loaded. |
| `questions` | Readers of the ten benchmarks' question files. |
| `gif` | Session GIFs. |
| `contracts` | Shared types: handles, cameras, boxes, events, results, error codes. |
| `testing` | Test helpers and recorded example episodes. |

</details>

<a id="tests"></a>

## 🧪 Tests

```bash
python -m pytest -q                                # a few minutes, no model calls
python -m point_cloud_skill.tools.refdoc           # rewrite the tool references after changing a tool's schema
```

Tests that need datasets or Mask3D skip when those are not configured, and a test fails when the tool references are out
of date. An opt-in test lets a real agent use the skill (`PCS_AGENT_TESTS=claude,codex`); it spends model calls. How to
run it is described at the top of [test_agents_cross_agent.py](tests/agents/test_agents_cross_agent.py).

<a id="documentation"></a>

## 📚 Documentation

The skill's own files are written for agents, but they are plain Markdown and useful to people too.

| to... | read |
|---|---|
| know the whole workflow, the concepts and the output format | [SKILL.md](.agents/skills/point-cloud-skill/SKILL.md) |
| follow four complete sessions with real output | [EXAMPLES.md](.agents/skills/point-cloud-skill/references/EXAMPLES.md) |
| look up a tool | [view](.agents/skills/point-cloud-skill/references/view.md), [candidate](.agents/skills/point-cloud-skill/references/candidate.md), [select](.agents/skills/point-cloud-skill/references/select.md), [measure](.agents/skills/point-cloud-skill/references/measure.md), [relation](.agents/skills/point-cloud-skill/references/relation.md), [edit](.agents/skills/point-cloud-skill/references/edit.md), [storage](.agents/skills/point-cloud-skill/references/storage.md), [answer](.agents/skills/point-cloud-skill/references/answer.md) |
| check what the candidate segmenters were tuned and trained on | [TUNING.md](point_cloud_skill/segment/TUNING.md), [MASK3D.md](point_cloud_skill/segment/MASK3D.md) |
| get ScanNet and the benchmarks | [docs/DATA.md](https://github.com/liuQuan98/point-cloud-harness/blob/main/docs/DATA.md) in point-cloud-harness |
| see the previous work both projects build on | [docs/PRIOR_WORK.md](https://github.com/liuQuan98/point-cloud-harness/blob/main/docs/PRIOR_WORK.md) in point-cloud-harness |

<a id="citation"></a>

## 📖 Citation

There is no paper yet. If you use this software, please cite the repository (GitHub's "Cite this repository" button
reads [CITATION.cff](CITATION.cff)):

```bibtex
@software{liu2026pointcloudskill,
  author  = {Liu, Quan},
  title   = {point-cloud-skill: an agent skill for working on 3D point clouds},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/liuQuan98/point-cloud-skill}
}
```

If you use the benchmark results or the evaluator, cite
[point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness#citation) instead.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

This project grew out of [point-cloud-harness](https://github.com/liuQuan98/point-cloud-harness), which is inspired and
supported by [Weihao Xuan](https://github.com/weihao1115) and [Junjue Wang](https://github.com/Junjue-Wang) from the
University of Tokyo.

The design of the session GIFs is inspired by [BV14nn66CE7e](https://www.bilibili.com/video/BV14nn66CE7e) by Charlie_Aya
on Bilibili.

<a id="licence"></a>

## 📄 Licence

The code and documentation in this repository are released under the [Apache License 2.0](LICENSE). point-cloud-skill is
derived from point-cloud-harness, also Apache 2.0 (see [NOTICE](NOTICE)).

No ScanNet data and no benchmark files are included. ScanNet is used under the [ScanNet Terms of
Use](http://www.scan-net.org/), and each benchmark keeps its own licence. Three of the session GIFs in `docs/assets/`
(`session_scanrefer.gif`, `session_sqa3d.gif`, `session_tv_size.gif`) are renders of ScanNet scans; use them in line
with the ScanNet Terms of Use.
