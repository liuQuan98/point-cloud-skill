"""Parameters of the geometric proposal pipeline.

Every value is in metres, degrees, CIELAB Delta-E (CIE76) or counts, as named. The fully resolved parameter dict
(defaults overridden by the caller's ``params``) goes into the proposal cache key, so changing a default changes every
key: bump :data:`ALGORITHM_VERSION` when an output changes for the same parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

#: Algorithm identifier recorded in every ProposalSet and in the cache key.
ALGORITHM = "pch.segment.geometric"
#: Bump when outputs change for identical parameters and seed.
ALGORITHM_VERSION = "1.3.0"


@dataclass(frozen=True)
class ProposalParams:
    """Resolved pipeline parameters. Units are in the field names.

    Neighbourhoods :

    - ``voxel_m``: the working voxel grid (world-origin aligned, 2 cm). Points are grouped into voxels; every point in
      a voxel gets the voxel's label. Voxel adjacency is the 26-neighbourhood on this grid.
    - ``link_knn`` / ``link_max_m``: the voxel graph used for plane borders, growth, patch adjacency and components
      is the 26-neighbourhood united with symmetric kNN links (``link_knn`` nearest voxel centroids, at most
      ``link_max_m`` long), so sparsely sampled surfaces (spacing above the voxel size) stay connected.
    - ``normal_knn``: normals and surface variation come from PCA over the ``normal_knn`` (20) nearest voxel centroids,
      about a 5 cm radius on a surface sampled at 2 cm.
    - ``part_*``: plane parts are found on a ``part_cell_m`` raster in the plane's own frame; see
      :mod:`point_cloud_skill.segment.parts`.
    """

    voxel_m: float = 0.02
    normal_knn: int = 20
    link_knn: int = 8                   # kNN links added to voxel adjacency (density-adaptive graph)
    link_max_m: float = 0.06            # longest kNN link

    # --- planes (seeded 1-point-plus-normal RANSAC; numpy, our own seeded sampling) ---
    plane_dist_m: float = 0.02          # inlier distance to the plane
    plane_angle_deg: float = 20.0       # inlier normal agreement (unsigned)
    plane_hypotheses: int = 128         # hypotheses per extraction round
    plane_eval_sample: int = 20000      # voxels scored per round (random subsample of the pool)
    plane_min_area_m2: float = 1.0      # minimum in-plane occupied area of a connected plane component
    plane_area_cell_m: float = 0.05     # in-plane occupancy cell for area and plane connectivity
    plane_edge_rings: int = 2           # adjacency rings added at a plane's border by distance only
    plane_max: int = 40                 # maximum number of plane candidates
    plane_max_failures: int = 6         # consecutive rounds without an accepted component before stopping
    plane_seed_curv_max: float = 0.02   # only voxels at most this surface variation seed hypotheses

    # --- fine patches (voxel-adjacency region growing over non-plane voxels) ---
    fine_angle_deg: float = 20.0        # neighbour normal angle scale (unsigned)
    fine_color_de: float = 20.0         # neighbour colour distance scale (CIELAB Delta-E, soft cue)
    fine_curv_max: float = 0.04         # voxels above this surface variation join a patch but do not propagate it
    fine_mix_de: float = 10.0           # voxels whose point colours spread more (RMS Delta-E) do not propagate
    fine_attach_max: float = 2.0        # max growth score for attaching a high-curvature voxel to a patch
    fine_min_voxels: int = 30           # smaller patches join their most-connected neighbour patch, else the plane they touch
    fine_max_extent_m: float = 2.0      # non-planar patches with a larger AABB diagonal are split
    planar_thickness_m: float = 0.02    # sqrt(smallest PCA eigenvalue) at or below this = planar

    # --- coarse merges (greedy agglomeration of adjacent fine patches) ---
    coarse_color_de: float = 25.0       # colour scale of the merge cost (CIELAB Delta-E of patch means)
    coarse_contact_full: float = 0.3    # contact ratio at which the contact cost reaches 0
    coarse_w_color: float = 1.0         # weight of the colour term
    coarse_tight: float = 0.5           # level "merge_tight": merge while cost <= this
    coarse_tight_max_extent_m: float = 2.5
    coarse_loose: float = 0.9           # level "merge_loose": merge while cost <= this
    coarse_loose_max_extent_m: float = 4.0
    cc_radius_m: float = 0.05           # level "components": Euclidean connected components radius

    # --- plane parts: flush wall-mounted / coplanar objects as children of vertical planes ---
    part_cell_m: float = 0.03           # in-plane raster cell
    part_h_scale_m: float = 0.008       # offset from the plane that counts as one normalised unit
    part_color_de: float = 8.0          # CIELAB Delta-E that counts as one normalised unit
    part_smooth_cells: float = 1.0      # Gaussian sigma of the raster smoothing, cells
    part_seed_grad: float = 0.15        # watershed seeds: edge strength below this (normalised units per cell)
    part_seed_min_cells: int = 4        # smallest seed area, cells
    part_merge: float = 1.0             # merge adjacent regions while their mean-feature distance is at most this
    part_boundary_grad: float = 0.5     # ... and the mean edge strength along their border is at most this
    part_open_cells: int = 2            # morphological opening of a region before shape tests, cells
    part_min_area_m2: float = 0.1       # smallest part (occupied core area)
    part_min_side_m: float = 0.2        # smallest side of a part's in-plane bounding box
    part_min_fill: float = 0.5          # core area / in-plane bounding-box area (rectangle-ish)
    part_max_frac: float = 0.85         # largest part as a fraction of its plane's points; 0 disables plane parts
    part_object_max_side_m: float = 3.0  # object-sized parts (both in-plane sides at most this ...)
    part_object_max_area_m2: float = 4.0  # (... and area at most this) also join the fine and coarse sets

    @classmethod
    def resolve(cls, params: dict[str, Any] | "ProposalParams" | None) -> "ProposalParams":
        """Defaults overridden by ``params`` (a dict of field names, or a ProposalParams). Unknown keys raise
        ``ValueError``; values are coerced to the field's type."""
        if params is None:
            return cls()
        if isinstance(params, ProposalParams):
            return params
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(params) - set(known))
        if unknown:
            raise ValueError(f"unknown proposal params: {unknown}")
        base = asdict(cls())
        for k, v in params.items():
            t = type(base[k])
            if t is int and (isinstance(v, bool) or int(v) != v):
                raise ValueError(f"param {k} must be an int, got {v!r}")
            base[k] = t(v)
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        """JSON form (all fields, resolved)."""
        return asdict(self)
