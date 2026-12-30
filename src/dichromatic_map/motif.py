"""Read a selected GB recurrence in both spatial and reference coordinates.

The integer steps belong to the existing layer bases. No new cell, deformation
or rotation is applied. Analysis coordinates and all spatial lengths use G1 a₀.
"""

from dataclasses import dataclass
from math import gcd
from numbers import Real

import numpy as np

from .crystal import CrystalGeometry
from .displacements import normalize_grain_displacements, whole_grain_displacement
from .guides import _unoriented, trace_transforms


@dataclass(frozen=True)
class Step:
    geometry: CrystalGeometry
    inverse: np.ndarray  # analysis x,y -> reference cubic coordinates in this grain's a
    half: np.ndarray  # actual translation in integer a/2 units
    count: int
    plane: tuple[int, int, int]  # plane spanned by the step and the zone axis
    s: float
    q: float


@dataclass(frozen=True)
class Motif:
    origin: np.ndarray
    t: np.ndarray
    n: np.ndarray
    length: float
    steps: tuple[Step, Step]
    shifts: np.ndarray


def _check_step(geo, transform, frame, reference, grain):
    message = "Select a current nonzero, forward return in GB periodicity"
    try:
        k = np.asarray(reference[f"k{grain}"])
        given = np.asarray(reference[f"v{grain}"], dtype=float)
        sq = np.array([reference[f"s{grain}"], reference[f"q{grain}"]], dtype=float)
    except (KeyError, ValueError, TypeError, OverflowError):
        raise ValueError(message) from None
    if (k.shape != (2,) or k.dtype.kind not in "iu" or not np.any(k)
            or any(abs(int(i)) > 100_000_000 for i in k)
            or given.shape != (2,) or sq.shape != (2,)):
        raise ValueError(message)
    half = geo.basis_half_indices @ k.astype(np.int64)
    vector = transform @ (half / 2)
    s, q = frame @ vector
    if (s <= 0 or not np.allclose(given, vector, rtol=1e-10, atol=1e-9)
            or not np.allclose(sq, [s, q], rtol=1e-10, atol=1e-9)):
        raise ValueError(message)
    axes = geo.frame[:, :2]
    inverse = axes @ np.linalg.inv(transform @ axes)
    plane = _unoriented(np.cross(geo.axis_indices, half))
    return Step(geo, inverse, half, gcd(*k), plane, float(s), float(q))


def read_motif(crystal, angle_deg, deformations, boundary, reference, anchor,
               translations=None, grain_displacements=None):
    """Validate the selected match against the current *physical* geometry."""
    if type(anchor) is not int or anchor not in (0, 1):
        raise ValueError("Choose G1 or G2 as the reference grain")
    if not isinstance(reference, dict):
        raise ValueError("Select a return in GB periodicity first")
    length = reference.get("length")
    if isinstance(length, bool) or not isinstance(length, Real) or not 0 < length <= 1000:
        raise ValueError("Invalid GB return length")
    points = np.asarray(boundary, dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Define a GB with two finite points")
    delta = points[1] - points[0]
    norm = np.hypot(*delta)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Define a GB with distinct endpoints")
    t = delta / norm
    n = np.array([-t[1], t[0]])
    histories = normalize_grain_displacements(grain_displacements)
    if any(op["bounds"] is not None for ops in histories for op in ops):
        raise ValueError("Regional shifts break bulk periodicity. Undo them before using a reference.")
    shifts = np.array([whole_grain_displacement(ops) for ops in histories])
    if translations is not None:
        base = np.asarray(translations, dtype=float)
        if base.shape != (2, 2) or not np.isfinite(base).all():
            raise ValueError("Use two finite translation vectors")
        shifts += base
    maps = trace_transforms(crystal, angle_deg, deformations)
    singular = np.linalg.svd(np.asarray(deformations, dtype=float), compute_uv=False)
    if singular.min() < 1e-3 or singular.max() > 1e3:
        raise ValueError("Deformation stretches must be between 0.001 and 1000")
    steps = tuple(_check_step(geo, scale * matrix, np.stack((t, n)), reference, g)
                  for g, (geo, matrix, scale) in enumerate(zip(crystal.geometries, maps, crystal.scales), 1))
    error = max(np.hypot(step.s - length, step.q) for step in steps)
    given = reference.get("error")
    if not isinstance(given, Real) or abs(given - error) > 1e-9 or not 0 <= given <= .50000001:
        raise ValueError("The return no longer matches this GB. Run GB periodicity again.")
    return Motif(points[0], t, n, float(length), steps, shifts)
