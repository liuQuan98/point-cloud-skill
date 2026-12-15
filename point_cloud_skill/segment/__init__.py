"""Deterministic proposals, hierarchy, seeded growth and immutable cached proposal sets.

Stage 1 (planes, fine patches, coarse merges, cache) and Stage 2 (``grow`` with positive and negative seeds, ``region``
restriction of ``propose``) are implemented, plus flush plane parts. Runtime inputs are point positions and colours
only. Nothing in this package reads GT labels or annotations. Defaults were tuned offline against S3DIS dev-split (Areas
1-4, 6) instance GT with point-cloud-harness's evaluator (``eval/scripts/tune_segment.py``); see ``TUNING.md`` for which data and GT shaped
which parameters.
"""

from point_cloud_skill.segment.cache import ProposalCache, load_npz, save_npz
from point_cloud_skill.segment.grow import GrowParams
from point_cloud_skill.segment.params import ALGORITHM, ALGORITHM_VERSION, ProposalParams
from point_cloud_skill.segment.pipeline import cache_key, children, grow, propose, propose_all, resolve_region
from point_cloud_skill.segment.types import (
    LEVELS,
    SCALES,
    Candidate,
    CandidateStats,
    ProposalCacheError,
    ProposalError,
    ProposalSet,
)

__all__ = [
    "ALGORITHM", "ALGORITHM_VERSION", "LEVELS", "SCALES", "Candidate", "CandidateStats", "GrowParams", "ProposalCache",
    "ProposalCacheError", "ProposalError", "ProposalParams", "ProposalSet", "cache_key", "children", "grow",
    "load_npz", "propose", "propose_all", "resolve_region", "save_npz",
]
