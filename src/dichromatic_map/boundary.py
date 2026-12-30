"""Tilt-boundary orientations in the unrotated analysis plane.

The GB contains the common viewing axis. Previewing a line or computing a
pair's alignment angle never changes the input lattices.
"""

from functools import lru_cache
from itertools import product
from math import atan2, ceil, degrees, floor, gcd
from numbers import Real

import numpy as np

from .crystal import misorientation_range, parse_axis, rotation_matrix_2d
from .guides import _indices, _unoriented, family_planes, trace_transforms


def _plane_indices(value):
    if isinstance(value, str):
        value = value.strip().replace("−", "-").replace("，", ",")
        if value.startswith(("{", "｛")) and value.endswith(("}", "｝")):
            value = value[1:-1]
    try:
        return parse_axis(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Enter nonzero (h k l), e.g. 331 or 3 -3 1 (reduced index limit 64).") from None


def _angle(vector):
    return degrees(atan2(vector[1], vector[0]))


def _wrap(angle):
    """Signed difference for unoriented lines, in degrees."""
    return (angle + 90.) % 180. - 90.


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _representative(vector):
    # Stable direction for B1 -> B2, independent of which sign of hkl was given.
    x, y = vector
    return (-vector if (y < 0 if abs(x) < 1e-14 else x < 0) else vector).tolist()


def _trace(geometry, transform, hkl, scale):
    """Shortest Bravais translation parallel to the plane trace.

    If A is the integer (a0/2) kernel basis of the zone, h·A k=0 specifies
    one primitive integer direction in the layer. This automatically handles
    the different centering rules for SC, FCC and BCC.
    """
    a, b = map(int, np.asarray(hkl) @ geometry.basis_half_indices)
    divisor = gcd(a, b)
    half = geometry.basis_half_indices @ [b // divisor, -a // divisor]
    uvw = _unoriented(half)
    vector = transform @ uvw
    return dict(plane=f"({_indices(hkl)})", direction=f"[{_indices(uvw)}]",
                vector=_representative(_unit(vector)),
                repeat=float(np.hypot(*(transform @ half)) * scale / 2))


def _pair_alignment(angle, gap, first, maximum):
    """Nearest allowed rigid rotation for these specific, unoriented traces.

    G1 and G2 turn by +dθ/2 and −dθ/2. The new gap is gap − dθ
    modulo 180°. Folding by crystal symmetry could change the signed pair.
    """
    if maximum is None:
        # F R(θ) is generally not R(θ) F, and resetting F changes the crystal.
        return dict(angle=None, vector=None, reason="Restore unstrained lattices before aligning.")
    target = angle + gap
    # Only tolerate roundoff at the endpoints. Prefer k=0 for a 90° tie
    # so that the two bisector choices retain their respective signs.
    tol = 1e-12
    low = ceil((-target - tol) / 180.)
    high = floor((maximum - target + tol) / 180.)
    if low > high:
        return dict(angle=None, vector=None,
                    reason=f"This pair cannot align within 0–{maximum:g}°. Select another pair.")
    k = min(max(0, low), high)
    target = float(min(maximum, max(0., target + 180. * k)))
    # An alternative 180° branch rotates the common trace by 90°.
    common = rotation_matrix_2d((target - angle) / 2) @ first
    return dict(angle=target, vector=_representative(common), reason="")


def boundary_options(crystal, angle_deg, deformations, mode, *, grain=0,
                     plane="0 0 1", inclination=0., family1="111", family2="331"):
    """Return GB construction choices, preserving all distinct family members.

    A pair's signed gap is the rotation from its G1 trace to its G2 trace
    modulo 180 degrees. The midpoint minimizes the maximum angular residual.
    Perpendicular traces have two equally good bisectors. Each pair also
    reports the target angle and common line for optional rigid alignment,
    or why that action is unavailable. Labels never feed back into calculations.
    """
    transforms = trace_transforms(crystal, angle_deg, deformations)
    if mode == "inclination":
        if (not isinstance(inclination, Real) or isinstance(inclination, bool)
                or not -180 <= inclination <= 180):
            raise ValueError("Inclination must be between −180° and 180°")
        v = rotation_matrix_2d(inclination)[:, 0].tolist()
        return [dict(label=f"φ = {inclination:.9g}°", vectors=[v], planes=[], middle=v, gap=0.)]

    def member(g, hkl):
        return _trace(crystal.geometries[g], transforms[g], hkl, crystal.scales[g])

    if mode == "plane":
        if type(grain) is not int or grain not in (0, 1):
            raise ValueError("Select G1 or G2")
        hkl = _unoriented(_plane_indices(plane))
        if crystal.geometries[grain].axis_indices @ hkl:
            raise ValueError(f"Plane must contain the G{grain+1} view axis (hu + kv + lw = 0)")
        item = member(grain, hkl)
        v = item["vector"]
        label = f"G{grain+1} {item['plane']} {item['direction']}"
        return [dict(label=label, vectors=[v], planes=[item["plane"]], middle=v, gap=0.)]
    if mode != "families":
        raise ValueError("Use plane, inclination or families mode")

    groups = []
    for g, family in enumerate((family1, family2)):
        normals = family_planes(crystal.geometries[g].axis_indices, _plane_indices(family))
        if not normals:
            raise ValueError(f"No member of the G{g+1} family contains its view axis")
        groups.append([member(g, hkl) for hkl in normals])
    maximum = (misorientation_range(lattice=crystal).maximum_deg
               if np.all(np.asarray(deformations) == np.eye(2)) else None)
    result = []
    for first, second in product(*groups):
        v1, v2 = first["vector"], second["vector"]
        gap = _wrap(_angle(v2) - _angle(v1))
        if abs(gap) < 1e-12:
            gap = 0.
        gaps = (-90., 90.) if abs(abs(gap) - 90.) < 1e-12 else (gap,)
        for delta in gaps:
            mid = rotation_matrix_2d(delta / 2) @ v1
            result.append(dict(
                label=f"{first['plane']} / {second['plane']}  {delta:+.7g}°",
                planes=[first["plane"], second["plane"]], vectors=[v1, v2],
                middle=_representative(mid), gap=delta,
                alignment=_pair_alignment(angle_deg, delta, v1, maximum),
            ))
    return sorted(result, key=lambda option: abs(option["gap"]))


@lru_cache(maxsize=64)
def _zone_normals(axis, limit):
    """All primitive in-zone normals in a Miller cube, in O(limit²)."""
    z = np.array(parse_axis(axis), dtype=np.int64)
    pivot = int(np.argmax(abs(z)))
    other = [i for i in range(3) if i != pivot]
    grid = np.arange(-limit, limit + 1, dtype=np.int64)
    pairs = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    numerator = -pairs @ z[other]
    keep = (numerator % z[pivot] == 0) & (abs(numerator) <= limit * abs(z[pivot]))
    h = np.empty((np.count_nonzero(keep), 3), dtype=np.int64)
    h[:, other] = pairs[keep]
    h[:, pivot] = numerator[keep] // z[pivot]
    h = h[np.gcd.reduce(abs(h), axis=1) == 1]
    positive = h[np.arange(len(h)), np.argmax(h != 0, axis=1)] > 0
    return h[positive]


def _index_grain(geometry, transform, scale, tangent, limit):
    # Pull the spatial covector back by the transpose of the direct map.
    normal = _unit(transform.T @ [-tangent[1], tangent[0]])
    h = _zone_normals(geometry.axis, limit)
    vectors = np.cross(geometry.axis_indices, h) @ transform.T
    offsets = _wrap(_angle(tangent) - np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0])))
    complexity = np.max(abs(h), axis=1)
    errors = abs(offsets)
    order = np.lexsort((complexity, errors))
    # Keep the closest three plus the best lower-index alternatives. These
    # alternatives expose how much precision is gained by raising the bound.
    candidates = []
    best_limit = limit + 1
    for rank, i in enumerate(order):
        if rank >= 3 and complexity[i] >= best_limit:
            continue
        best_limit = min(best_limit, complexity[i])
        item = _trace(geometry, transform, h[i], scale)
        delta = float(offsets[i])
        label = f"{item['plane']} {item['direction']}  {delta:+.7g}°"
        item.update(label=label, deviation=delta)
        candidates.append(item)
    if candidates:
        first = candidates[0]
        label = f"{first['label']}\nTrace repeat {first['repeat']:.8g} a₀"
    else:
        label = "No plane in range. Increase the index bound."
    return dict(normal=normal.tolist(), candidates=candidates, label=label)


def index_boundary(crystal, angle_deg, deformations, boundary, max_index=12):
    """Index an actual GB against each grain independently, without snapping.

    Lengths are in G1 a0 units. Each repeat belongs to the candidate trace,
    not necessarily to the GB. Inclination is measured from analysis x.
    """
    if type(max_index) is not int or not 1 <= max_index <= 48:
        raise ValueError("Maximum Miller index must be an integer between 1 and 48")
    points = np.asarray(boundary, dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Specify two finite boundary points")
    vector = points[1] - points[0]
    if np.hypot(*vector) <= 1e-12:
        raise ValueError("Boundary points must be distinct")
    tangent = _unit(vector)
    inclination = _wrap(_angle(tangent))
    transforms = trace_transforms(crystal, angle_deg, deformations)
    grains = [_index_grain(geo, transform, scale, tangent, max_index)
              for geo, transform, scale in zip(crystal.geometries, transforms, crystal.scales)]
    lines = [f"GB φ = {inclination:+.8f}° · analysis x"]
    for g, item in enumerate(grains, start=1):
        normal = " ".join(f"{v:+.6f}" for v in item["normal"])
        lines.extend((f"G{g}  {item['label']}", f"Normal  {normal}"))
    return dict(inclination=inclination, grains=grains, summary="\n".join(lines))
