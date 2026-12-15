"""Task texts for benchmark questions: one of six fixed templates per benchmark, with the answer format each
benchmark expects.

==============  ==============================  ====================================================================
template        benchmarks                      notes
==============  ==============================  ====================================================================
``open_qa``     ScanQA, RelSpatialQA
``situated_qa`` SQA3D, MSQA, Real-3DQA          ``Situation: ...`` plus a line pointing to ``view.ego``
``yesno``       3D-POPE
``mc_coord``    AbsSpatialQA                    the four coordinate options are part of the question
``caption``     Scan2Cap                        preceded by :data:`ICL_HEADER` and the five :data:`ICL_EXAMPLES`
``refer``       ScanRefer, Multi3DRefer         the answer is the grounding of every described object
==============  ==============================  ====================================================================

The ICL examples are five ScanRefer *training* descriptions (other scenes), shown for the expected caption style.
"""

from __future__ import annotations

from typing import Any

EGO_LINE = "The observer's pose (position and facing direction) is available through view.ego and the ego frame."
_ANSWER_RULES = ("Answer the question about the scene.\nUse a short noun phrase or spatial phrase, usually 1–5 "
                 "words.\nUse an Arabic numeral for a count.\nDo not repeat the question.\nProvide your single best "
                 "answer, without alternatives or explanation.\nDo not replace object names with handles or ids.\n\n")
#: The task templates (see the module docstring).
TEMPLATES: dict[str, str] = {
    "open_qa": _ANSWER_RULES + "Question: {question}",
    "situated_qa": _ANSWER_RULES + "Situation: {situation}\n" + EGO_LINE + "\nQuestion: {question}",
    "yesno": ("Determine whether the object category asked about is present\nin the scanned scene represented by the "
              "point cloud.\nDo not infer presence merely because an object would normally\noccur in this type of "
              "room.\nReturn exactly one word: Yes or No.\n\nQuestion: {question}"),
    "mc_coord": ("Coordinates are in metres in the scene frame (world): z points up; x and y are horizontal.\n"
                 "Question: {question}\nAnswer with exactly one letter: A, B, C or D."),
    "caption": ("Describe the given object (outlined in cyan in the views) in one sentence, as in a dense-captioning "
                "dataset: its appearance and its position relative to nearby objects."),
    "refer": ('Find every object that the description refers to: it may be zero, one or several objects.\n'
              'Ground every point of the described object (all of them if several) in answer.final with role '
              '"target"; ground nothing if no object matches.\n'
              "Give a short answer text (e.g. the object's name).\n\n"
              'Description: {question}'),
}
ICL_HEADER = ("Example descriptions of other objects, written by annotators of this dataset for other scenes "
              "(they show the expected style only):")
ICL_EXAMPLES: tuple[str, ...] = (
    "this is a light brown nightstand, with a lamp on top that is comprised of three rings mounted on a black stand.  "
    "this nightstand sits against a wall, between two beds that each have white sheets and a brown cover.",
    "it is a white desk. the white desk is sitting in front of the wall.",
    "the chair is pulled slightly away from the table. there is another chair to the right of the chair. there is a "
    "tablet, keyboard and a container on the table where the chair is.",
    "there is a black door. placed between another two doors.",
    "this small plastic trash bin is actually a bucket. it is under the desk near the printer.",
)
#: Template of each benchmark (``qa`` benchmarks: ``situated_qa`` when the item has a situation).
BENCH_TEMPLATE: dict[str, str] = {"scanqa": "open_qa", "relspatialqa": "open_qa", "sqa3d": "situated_qa",
                                  "msqa": "situated_qa", "real3dqa": "situated_qa", "pope": "yesno",
                                  "absspatialqa": "mc_coord", "scan2cap": "caption", "scanrefer": "refer",
                                  "multi3drefer": "refer"}
#: Answer kind of each template: what the answer is expected to look like.
ANSWER_KIND: dict[str, str] = {"open_qa": "open_qa", "situated_qa": "open_qa", "yesno": "yesno", "mc_coord": "mc",
                               "caption": "caption", "refer": "refer"}


def template_for(bench: str, row: dict[str, Any]) -> str:
    """Template id of one question row of ``bench``."""
    tid = BENCH_TEMPLATE[bench]
    if tid == "situated_qa" and not row.get("situation"):
        return "open_qa"
    return tid


def task_text(bench: str, row: dict[str, Any], *, ego: bool) -> tuple[str, str]:
    """``(template_id, task text)`` for one question row (``question``, ``situation``); ``ego``: the item has an
    observer pose (otherwise the ``view.ego`` line is left out)."""
    tid = template_for(bench, row)
    t = TEMPLATES[tid]
    if tid == "situated_qa" and not ego:
        t = t.replace(EGO_LINE + "\n", "")
    fields = {"question": str(row["question"]).rstrip("\n")}
    if tid == "situated_qa":
        fields["situation"] = str(row["situation"]).strip()
    text = t.format(**fields).rstrip("\n")
    if tid == "caption":
        text = ICL_HEADER + "\n" + "\n".join(f"- {e}" for e in ICL_EXAMPLES) + "\n\n" + text
    return tid, text


__all__ = ["ANSWER_KIND", "BENCH_TEMPLATE", "EGO_LINE", "ICL_EXAMPLES", "ICL_HEADER", "TEMPLATES", "task_text",
           "template_for"]
