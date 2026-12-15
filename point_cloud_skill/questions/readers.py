"""Readers of the ten benchmarks' own question files (the public release files, unmodified).

Each reader takes the benchmark's download folder and returns one row per item in the file's order, plus the files
it read. A row holds only what a task needs: ``id`` (the benchmark's item id), ``scene`` (ScanNet scan id),
``question``, and where present ``situation``, the raw observer pose (``pose_raw``) and Scan2Cap's ``pred_id``.
Answers are not part of a row.

=============  ===========================================  ====================================================
bench          files in the download folder                 item id
=============  ===========================================  ====================================================
scanqa         ``ScanQA_v1.0_val.json``                      ``question_id``
scan2cap       ``scan2cap_mask3d_val.json``,                 ``<scan>|<obj_id>``
               ``mask3d_inst_seg/<scan>.pt``
sqa3d          ``v1_balanced_questions_test_scannetv2.json``, ``str(question_id)``
               ``v1_balanced_sqa_annotations_test_scannetv2.json``
msqa           ``situated_qa_test_pure_txt.json``            ``msqa_<index>``
real3dqa       ``data/test/debiased_test.jsonl`` (or         ``question_id``
               ``debiased_test.jsonl``)
relspatialqa   ``Rel_SpatialQA.json``                        ``question_id``
absspatialqa   ``Abs_SpatialQA.json``                        ``question_id``
pope           ``scannet_scannet200.zip`` (or the folder of  the release's ``id``
               its ``{random,popular,adversarial}_template_1.json``; the zip path itself is accepted too)
scanrefer      ``ScanRefer_filtered_val.json``               ``<scan>|<object_id>|<ann_id>``
multi3drefer   ``multi3drefer_val.json``                     ``<scan>|<ann_id>``
=============  ===========================================  ====================================================

3D-POPE items are the three sampling files in the order random, popular, adversarial, each in file order.

RelSpatialQA template fix (``fixes/relspatialqa_fix.json``): ScanReQA's ``Rel_SpatialQA.json`` has 11 items whose
question or answer repeats the object phrase (a template appended the object to a reversed relation that already
ended with it) and one group of 2 items that is not a spatial relation. :func:`apply_relspatialqa_fix` corrects the 11
and drops the 2 whenever the questions are read; the upstream file is never modified. Each correction is applied
only to an item that still carries the recorded upstream question and answers, so a different version of the file
is read as it is.
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any, Callable

#: The ten benchmarks.
BENCHES: tuple[str, ...] = ("scanqa", "scan2cap", "sqa3d", "msqa", "real3dqa", "relspatialqa", "absspatialqa",
                            "pope", "scanrefer", "multi3drefer")
#: Benchmarks whose items come with an observer situation and pose.
SITUATED: tuple[str, ...] = ("sqa3d", "msqa", "real3dqa")
#: Situated benchmarks whose pose conversion reads the ScanNet scan (``<scan>.txt`` and the PLY's bounding box).
NEEDS_SCANS: tuple[str, ...] = ("sqa3d", "real3dqa")
SCAN2CAP_QUESTION = "Describe this object."
POPE_KINDS = ("random", "popular", "adversarial")
POPE_ZIP = "scannet_scannet200.zip"
RELSPATIALQA_FIX = Path(__file__).resolve().parent / "fixes" / "relspatialqa_fix.json"

Rows = list[dict[str, Any]]


def check_bench(bench: str) -> str:
    """``bench`` if it is one of :data:`BENCHES`, else ValueError."""
    if bench not in BENCHES:
        raise ValueError(f"unknown benchmark {bench!r}; expected one of {', '.join(BENCHES)}")
    return bench


def _json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _need(folder: Path, bench: str, *names: str) -> list[Path]:
    """The files ``names`` under ``folder``; FileNotFoundError naming the first missing one."""
    out = []
    for n in names:
        p = folder / n
        if not p.is_file():
            raise FileNotFoundError(f"{bench}: expected {n} in the benchmark folder {folder}")
        out.append(p)
    return out


def download_folder(bench: str, questions: str | os.PathLike) -> Path:
    """The download folder given as ``questions``: a folder, or (convenience) one of its files, whose folder is
    used. 3D-POPE keeps a zip path as is. FileNotFoundError when the path does not exist."""
    p = Path(questions).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"{bench}: benchmark folder not found: {p}")
    if p.is_file() and not (bench == "pope" and zipfile.is_zipfile(p)):
        return p.parent
    return p


# ------------------------------------------------------------------------------------------------ readers
def scanqa(folder: Path) -> tuple[Rows, list[Path]]:
    """ScanQA validation set (``ScanQA_v1.0_val.json``)."""
    (f,) = _need(folder, "scanqa", "ScanQA_v1.0_val.json")
    return [{"id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"]} for r in _json(f)], [f]


def sqa3d(folder: Path) -> tuple[Rows, list[Path]]:
    """SQA3D test set (questions file for the situation and question, annotations file for the pose)."""
    fq, fa = _need(folder, "sqa3d", "v1_balanced_questions_test_scannetv2.json",
                   "v1_balanced_sqa_annotations_test_scannetv2.json")
    ann = {r["question_id"]: r for r in _json(fa)["annotations"]}
    rows = []
    for q in _json(fq)["questions"]:
        a = ann.get(q["question_id"])
        if a is None:
            raise ValueError(f"sqa3d: question {q['question_id']} has no annotation entry (pose) in {fa}")
        rows.append({"id": str(q["question_id"]), "scene": q["scene_id"], "question": q["question"],
                     "situation": q["situation"], "pose_raw": {"position": a["position"], "rotation": a["rotation"]}})
    return rows, [fq, fa]


def real3dqa(folder: Path) -> tuple[Rows, list[Path]]:
    """Real-3DQA debiased test set (``data/test/debiased_test.jsonl``, or ``debiased_test.jsonl`` directly)."""
    f = folder / "data" / "test" / "debiased_test.jsonl"
    if not f.is_file():
        f = folder / "debiased_test.jsonl"
    if not f.is_file():
        raise FileNotFoundError(f"real3dqa: expected data/test/debiased_test.jsonl in the benchmark folder {folder}")
    return [{"id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"],
             "situation": r["situation"], "pose_raw": {"position": r["position"], "rotation": r["rotation"]}}
            for r in _jsonl(f)], [f]


def msqa(folder: Path) -> tuple[Rows, list[Path]]:
    """MSQA test set, pure-text release (``situated_qa_test_pure_txt.json``), ids ``msqa_<index>``, file order."""
    (f,) = _need(folder, "msqa", "situated_qa_test_pure_txt.json")
    rows = [{"id": f"msqa_{r['index']}", "scene": r["scene_id"], "question": r["question"],
             "situation": r["situation"], "pose_raw": {"position": r["position"], "rotation": r["rotation"]}}
            for r in _json(f)]
    return rows, [f]


def apply_relspatialqa_fix(rows: list[dict[str, Any]], fix: str | os.PathLike | None = None) -> list[dict[str, Any]]:
    """``rows`` of ``Rel_SpatialQA.json`` with the shipped fix applied (new dicts; ``rows`` is not modified): each
    listed item that still has its recorded upstream question and answers is corrected (``question``/``answers``
    replaced, ``"fixed": True`` added) or dropped; other items are kept as they are."""
    fx = _json(Path(fix) if fix is not None else RELSPATIALQA_FIX)

    def matches(r: dict[str, Any], e: dict[str, Any]) -> bool:
        return {"question": r.get("question"), "answers": r.get("answers")} == e["original"]

    out = []
    for r in rows:
        i = str(r["question_id"])
        if i in fx["drop"] and matches(r, fx["drop"][i]):
            continue
        if i in fx["replace"] and matches(r, fx["replace"][i]):
            e = fx["replace"][i]
            r = {**r, **{k: e[k] for k in ("question", "answers") if k in e}, "fixed": True}
        else:
            r = dict(r)
        out.append(r)
    return out


def relspatialqa(folder: Path) -> tuple[Rows, list[Path]]:
    """ScanReQA RelSpatialQA (``Rel_SpatialQA.json``) with the template fix applied (module docstring)."""
    (f,) = _need(folder, "relspatialqa", "Rel_SpatialQA.json")
    rows = apply_relspatialqa_fix(_json(f))
    return [{"id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"],
             **({"fixed": True} if r.get("fixed") else {})} for r in rows], [f]


def absspatialqa(folder: Path) -> tuple[Rows, list[Path]]:
    """ScanReQA AbsSpatialQA (``Abs_SpatialQA.json``; the four coordinate options A-D are in the question)."""
    (f,) = _need(folder, "absspatialqa", "Abs_SpatialQA.json")
    return [{"id": str(r["question_id"]), "scene": r["scene_id"], "question": r["question"]} for r in _json(f)], [f]


def pope(folder: Path) -> tuple[Rows, list[Path]]:
    """3D-POPE on ScanNet200, template 1 (module docstring for the accepted layouts and the order)."""
    names = {k: f"{k}_template_1.json" for k in POPE_KINDS}
    if folder.is_dir() and all((folder / n).is_file() for n in names.values()):
        files = {k: folder / n for k, n in names.items()}
        data = {k: _json(p) for k, p in files.items()}
        read = list(files.values())
    else:
        z = folder / POPE_ZIP if folder.is_dir() else folder
        if not z.is_file():
            raise FileNotFoundError(f"pope: expected {POPE_ZIP} (or its *_template_1.json files) in {folder}")
        with zipfile.ZipFile(z) as zf:
            members = set(zf.namelist())
            missing = [n for n in names.values() if n not in members]
            if missing:
                raise FileNotFoundError(f"pope: {z} does not hold {missing}")
            data = {k: json.loads(zf.read(n)) for k, n in names.items()}
        read = [z]
    rows = []
    for kind in POPE_KINDS:
        for r in data[kind]:
            rows.append({"id": str(r["id"]), "scene": r["scene_id"],
                         "question": r["conversations"][0]["value"].replace("<image>", "").strip()})
    return rows, read


def scanrefer(folder: Path) -> tuple[Rows, list[Path]]:
    """ScanRefer validation set (``ScanRefer_filtered_val.json``)."""
    (f,) = _need(folder, "scanrefer", "ScanRefer_filtered_val.json")
    return [{"id": f"{r['scene_id']}|{r['object_id']}|{r['ann_id']}", "scene": r["scene_id"],
             "question": r["description"]} for r in _json(f)], [f]


def multi3drefer(folder: Path) -> tuple[Rows, list[Path]]:
    """Multi3DRefer validation set (``multi3drefer_val.json``, zero-target descriptions included)."""
    (f,) = _need(folder, "multi3drefer", "multi3drefer_val.json")
    return [{"id": f"{r['scene_id']}|{r['ann_id']}", "scene": r["scene_id"], "question": r["description"]}
            for r in _json(f)], [f]


def scan2cap(folder: Path) -> tuple[Rows, list[Path]]:
    """Scan2Cap validation objects matched to Mask3D proposals (``scan2cap_mask3d_val.json``). ``pred_id`` is the
    proposal index in ``mask3d_inst_seg/<scan>.pt``: the object to describe."""
    (f,) = _need(folder, "scan2cap", "scan2cap_mask3d_val.json")
    return [{"id": f"{r['scene_id']}|{r['obj_id']}", "scene": r["scene_id"], "question": SCAN2CAP_QUESTION,
             "pred_id": int(r["pred_id"])} for r in _json(f)], [f]


def proposals_file(folder: Path, scan: str) -> Path:
    """``<folder>/mask3d_inst_seg/<scan>.pt``: the Mask3D proposals Scan2Cap's ``pred_id`` indexes."""
    return folder / "mask3d_inst_seg" / f"{scan}.pt"


READERS: dict[str, Callable[[Path], tuple[Rows, list[Path]]]] = {
    "scanqa": scanqa, "scan2cap": scan2cap, "sqa3d": sqa3d, "msqa": msqa, "real3dqa": real3dqa,
    "relspatialqa": relspatialqa, "absspatialqa": absspatialqa, "pope": pope, "scanrefer": scanrefer,
    "multi3drefer": multi3drefer}


def read_rows(bench: str, questions: str | os.PathLike) -> tuple[Rows, list[Path]]:
    """``(rows, files read)`` of ``bench`` from its download ``questions`` (every scene, file order)."""
    return READERS[check_bench(bench)](download_folder(bench, questions))


__all__ = ["BENCHES", "NEEDS_SCANS", "READERS", "RELSPATIALQA_FIX", "SCAN2CAP_QUESTION", "SITUATED",
           "apply_relspatialqa_fix", "check_bench", "download_folder", "proposals_file", "read_rows"]
