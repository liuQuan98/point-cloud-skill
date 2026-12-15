"""Benchmark questions as task input for a ScanNet scene.

```python
from point_cloud_skill.questions import list_questions, read_question
list_questions("scanqa", "/data/ScanQA", "scene0011_00")       # [{"idx": 0, "item_id": ..., "question": ...}, ...]
q = read_question("sqa3d", "/data/SQA3D", "scene0050_00", 0, scannet_root="/data/ScanNet/scans")
q.task, q.situation, q.observer                                 # task text, situation, {"position", "yaw_deg"}
```

``questions`` is the benchmark's download folder (the files each benchmark needs are listed in
:mod:`point_cloud_skill.questions.readers`); ``idx`` is the 0-based position of the question among that scene's
questions in file order. The record holds the task text, the benchmark's own question and situation, the observer
pose in the frame of the loaded ScanNet scene (the ``scannet`` adapter's default, axis-aligned load), the given
object's point ids (Scan2Cap) and the benchmark's item id. Answers are not read into it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from point_cloud_skill.questions.poses import centred_pose_to_aligned, msqa_pose, observer_from_pose, scan_frame
from point_cloud_skill.questions.proposals import ProposalFileError, proposal_point_ids, read_proposals
from point_cloud_skill.questions.readers import (BENCHES, NEEDS_SCANS, SITUATED, check_bench, download_folder,
                                                 proposals_file, read_rows)
from point_cloud_skill.questions.tasks import ANSWER_KIND, task_text

#: Characters of the one-line question in :func:`list_questions` (longer questions end in "...").
LIST_WIDTH = 160


@dataclass(frozen=True)
class GivenObject:
    """The object a question hands over (Scan2Cap: the object to describe).

    - ``point_ids``: sorted unique int64 point ids of the ScanNet scene loaded with every vertex (PLY vertex rows).
    - ``proposal_id``: the row of the scene's Mask3D proposal file (Scan2Cap ``pred_id``).
    - ``source``: where the ids came from (proposal file name and row), for provenance.
    """

    point_ids: np.ndarray
    proposal_id: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {"point_ids": [int(i) for i in self.point_ids], "proposal_id": int(self.proposal_id),
                "source": self.source}


@dataclass(frozen=True)
class Question:
    """One benchmark question as a task record.

    - ``bench``, ``item_id`` (the benchmark's own id), ``scene`` (ScanNet scan id), ``idx`` (0-based among the
      scene's questions, file order).
    - ``task``: the task text (template of :mod:`point_cloud_skill.questions.tasks`, with the situation and the
      question in it); ``template_id`` and ``answer_kind`` (``open_qa`` | ``yesno`` | ``mc`` | ``caption`` |
      ``refer``) name its form.
    - ``question``: the benchmark's own question text; ``situation``: its situation text or None.
    - ``observer``: ``{"position": [x, y, z], "yaw_deg": θ}`` in the loaded scene's frame (forward =
      (cos θ, sin θ, 0); z carries no information), or None.
    - ``given_object``: :class:`GivenObject` or None.
    - ``source_files``: absolute paths of the files read for this record (question files, ScanNet files for the
      pose, the proposal file).
    """

    bench: str
    item_id: str
    scene: str
    idx: int
    task: str
    template_id: str
    answer_kind: str
    question: str
    situation: str | None = None
    observer: dict[str, Any] | None = None
    given_object: GivenObject | None = None
    source_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Every field, JSON-serialisable (``given_object`` as a dict with a ``point_ids`` list)."""
        return {"bench": self.bench, "item_id": self.item_id, "scene": self.scene, "idx": self.idx,
                "task": self.task, "template_id": self.template_id, "answer_kind": self.answer_kind,
                "question": self.question, "situation": self.situation, "observer": self.observer,
                "given_object": self.given_object.to_dict() if self.given_object is not None else None,
                "source_files": list(self.source_files)}


def _check_scene(scene: str) -> str:
    from point_cloud_skill.data.scannet import check_scene_id

    return check_scene_id(scene)


def scene_rows(bench: str, questions: str | os.PathLike, scene: str) -> tuple[list[dict[str, Any]], list[Path]]:
    """``(rows of scene, files read)``: the scene's question rows in file order (see
    :mod:`point_cloud_skill.questions.readers` for the row fields)."""
    rows, files = read_rows(check_bench(bench), questions)
    scene = _check_scene(scene)
    return [r for r in rows if r["scene"] == scene], files


def question_scenes(bench: str, questions: str | os.PathLike) -> list[str]:
    """Sorted ScanNet scan ids that have at least one question in ``bench``."""
    rows, _ = read_rows(check_bench(bench), questions)
    return sorted({r["scene"] for r in rows})


def one_line(text: str, width: int = LIST_WIDTH) -> str:
    """``text`` with whitespace collapsed to single spaces, cut to ``width`` characters (ending in ``...``)."""
    s = re.sub(r"\s+", " ", str(text)).strip()
    return s if len(s) <= width else s[: width - 3].rstrip() + "..."


def list_questions(bench: str, questions: str | os.PathLike, scene: str) -> list[dict[str, Any]]:
    """The scene's questions in file order: ``[{"idx": int, "item_id": str, "question": str}, ...]``, the question
    on one line (situation first for situated benchmarks: ``"<situation> | <question>"``). Empty when the scene has
    no questions in this benchmark."""
    rows, _ = scene_rows(bench, questions, scene)
    out = []
    for i, r in enumerate(rows):
        q = f"{r['situation']} | {r['question']}" if r.get("situation") else r["question"]
        out.append({"idx": i, "item_id": r["id"], "question": one_line(q)})
    return out


def _observer(bench: str, row: dict[str, Any], scene: str, scannet_root: str | os.PathLike | None,
              files: list[str]) -> dict[str, Any] | None:
    raw = row.get("pose_raw")
    if raw is None:
        return None
    if bench == "msqa":
        return observer_from_pose(msqa_pose(raw["position"], raw["rotation"]))
    if scannet_root is None:
        raise ValueError(f"{bench} questions need the ScanNet root (the folder holding the sceneXXXX_XX scan "
                         f"folders) to convert the observer pose")
    from point_cloud_skill.data.scannet import scene_files

    ply, meta = scene_files(Path(scannet_root).expanduser(), scene)
    m, c = scan_frame(Path(scannet_root).expanduser(), scene)
    files += [str(ply.resolve()), str(meta.resolve())]
    return observer_from_pose(centred_pose_to_aligned(raw["position"], raw["rotation"], m, c))


def read_question(bench: str, questions: str | os.PathLike, scene: str, idx: int, *,
                  scannet_root: str | os.PathLike | None = None) -> Question:
    """The question at position ``idx`` (0-based, file order) among ``scene``'s questions of ``bench``, read from
    the download folder ``questions``.

    ``scannet_root`` (the folder holding the ``sceneXXXX_XX`` scan folders, or a copy holding this scene's
    ``_vh_clean_2.ply`` and ``.txt``) is needed for SQA3D and Real-3DQA, whose poses are stored relative to the raw
    scan. Raises ValueError (unknown benchmark, bad scene id, missing ``scannet_root``, unusable proposal),
    IndexError (``idx`` out of range, also when the scene has no questions), FileNotFoundError (a benchmark or
    ScanNet file is missing).
    """
    bench = check_bench(bench)
    rows, read = scene_rows(bench, questions, scene)
    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
        raise ValueError(f"idx must be an integer, got {idx!r}")
    if not 0 <= int(idx) < len(rows):
        raise IndexError(f"{bench}: scene {scene} has {len(rows)} question(s); idx {idx} is out of range"
                         + (f" (valid: 0..{len(rows) - 1})" if rows else ""))
    idx = int(idx)
    row = rows[idx]
    files = [str(p.resolve()) for p in read]
    observer = _observer(bench, row, scene, scannet_root, files)
    given = None
    if row.get("pred_id") is not None:
        pf = proposals_file(download_folder(bench, questions), scene)
        if not pf.is_file():
            raise FileNotFoundError(f"{bench}: expected mask3d_inst_seg/{scene}.pt in the benchmark folder "
                                    f"(the Mask3D proposals the question's object refers to)")
        try:
            ids = proposal_point_ids(read_proposals(pf), int(row["pred_id"]))
        except (ProposalFileError, IndexError) as e:
            raise ValueError(f"{bench} item {row['id']}: {e}") from None
        ids.flags.writeable = False
        given = GivenObject(point_ids=ids, proposal_id=int(row["pred_id"]),
                            source=f"mask3d_inst_seg/{scene}.pt row {int(row['pred_id'])}")
        files.append(str(pf.resolve()))
    tid, text = task_text(bench, row, ego=observer is not None)
    return Question(bench=bench, item_id=str(row["id"]), scene=scene, idx=idx, task=text, template_id=tid,
                    answer_kind=ANSWER_KIND[tid], question=str(row["question"]), situation=row.get("situation"),
                    observer=observer, given_object=given, source_files=tuple(files))


__all__ = ["BENCHES", "GivenObject", "NEEDS_SCANS", "Question", "SITUATED", "list_questions", "one_line",
           "question_scenes", "read_question", "scene_rows"]
