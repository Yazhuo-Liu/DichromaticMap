"""Edge-on cubic plane traces in the model's analysis frame.

Indices identify material planes and direct-lattice directions. A guide
represents an orientation through a chosen point, not a particular occupied
plane or the shortest allowed translation of the Bravais lattice.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd

import numpy as np

from .crystal import PROPER_CUBIC_ROTATIONS, Bicrystal, parse_axis, rotation_matrix_2d

GUIDE_FAMILIES = ("100", "110", "111", "112")


def default_guides():
    """Independent display settings for a new viewer or a pre-guide file."""
    return dict(enabled=False, families=[["100", "111"], ["100", "111"]],
                label="plane", anchor=[0.0, 0.0])


@dataclass(frozen=True)
class ZoneTrace:
    family: str
    hkl: tuple[int, int, int]
    uvw: tuple[int, int, int]


def _unoriented(indices):
    """Reduce a nonzero integer triple, choosing the first nonzero sign positive."""
    values = tuple(map(int, indices))
    divisor = gcd(*values)
    if next(i for i in values if i) < 0:
        divisor = -divisor
    return tuple(i // divisor for i in values)


def family_planes(axis, seed):
    """All distinct unoriented members of a cubic family in a zone."""
    z = np.asarray(axis, dtype=np.int64)
    normals = {_unoriented(rotation @ seed) for rotation in PROPER_CUBIC_ROTATIONS}
    return [h for h in sorted(normals) if z @ h == 0]


def zone_traces(axis) -> tuple[ZoneTrace, ...]:
    """Distinct traces of the four guide families for a cubic zone axis."""
    return _zone_traces(parse_axis(axis))


@lru_cache(maxsize=128)
def _zone_traces(axis):
    z = np.asarray(axis, dtype=np.int64)
    traces = []
    for family in GUIDE_FAMILIES:
        seed = np.array(list(family), dtype=np.int64)
        # Opposite normals describe the same unoriented plane. After the
        # zone-law test each such normal defines one distinct in-plane line.
        for hkl in family_planes(z, seed):
            traces.append(ZoneTrace(family, hkl, _unoriented(np.cross(z, hkl))))
    return tuple(traces)


def _indices(values):
    return " ".join(map(str, values)).replace("-", "−")


def crystal_guides(crystal: Bicrystal, angle_deg, deformations):
    """JSON-ready oriented guides for both viewers, before display rotation.

    For a direct trace t, the plotted line follows F R t. Equivalently its
    normal follows F^{-T} R n. The polar rotation alone would omit shear.
    Grain translations and positive lattice scales do not change direction.
    """
    guides = []
    for grain, transform in enumerate(trace_transforms(crystal, angle_deg, deformations)):
        geometry = crystal.geometries[grain]
        for trace in zone_traces(geometry.axis):
            vector = transform @ trace.uvw
            guides.append(dict(
                grain=grain, family=trace.family, plane=f"({_indices(trace.hkl)})",
                direction=f"[{_indices(trace.uvw)}]", vector=(vector / np.linalg.norm(vector)).tolist(),
            ))
    return guides


def trace_transforms(crystal, angle_deg, deformations):
    """Cubic to analysis maps for direct vectors in each material zone."""
    gradients = np.asarray(deformations, dtype=float)
    if (not np.isfinite(angle_deg) or gradients.shape != (2, 2, 2)
            or not np.all(np.isfinite(gradients)) or np.any(np.linalg.det(gradients) <= 0)):
        raise ValueError("Traces require a finite angle and two orientation-preserving deformations")
    return tuple(
        gradients[g] @ rotation_matrix_2d(sign * angle_deg / 2) @ geometry.frame[:, :2].T
        for g, (geometry, sign) in enumerate(zip(crystal.geometries, (1, -1)))
    )
