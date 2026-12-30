"""Layer-preserving translational recurrence along a straight tilt boundary.

In each grain compare L t to all translations in the *same axial phase*.
Only uniform deformations enter those translations. A return of the two
projected patterns need not describe atomic relaxation, a DSC vector, a
dislocation spacing, or a two-dimensional interface supercell.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import StringIO
from math import gcd, hypot, ulp
from numbers import Real

import numpy as np

from .cells import bases, reduce_cell
from .crystal import Bicrystal, GeometryLimitError
from .guides import _indices


# Bound both the temporary strip and the number of breakpoints shared with
# the viewers. Never silently truncate the set of translations or returns.
_MAX_SITES = 100_000
_MAX_INTERVALS = 24_000
_LIMIT = "Too many lattice translations for recurrence analysis. Reduce the maximum length."


def _translations(basis, frame, length):
    """Enumerate a guaranteed superset of nearest sites, with original indices.

    Rounding coefficients in any primitive basis u,v places a point within
    R = max(|u+v|, |u-v|)/2 of a site. Gauss reduction shrinks this bound
    without changing the lattice. A nearest site for 0 <= L <= length must
    lie in -R <= s <= length+R, |q| <= R in tangent/left-normal coordinates.
    """
    unit = np.eye(2, dtype=np.int64)
    transform, _, reduced = reduce_cell(unit, unit, basis)
    u, v = (frame @ reduced).T
    radius = max(np.linalg.norm(u + v), np.linalg.norm(u - v)) / 2
    # Round the strip outwards before computing integer row limits.
    radius += 64 * np.finfo(float).eps * max(length, radius)
    low = np.array([-radius, -radius])
    high = np.array([length + radius, radius])
    corners = np.array([low, high, [low[0], high[1]], [high[0], low[1]]])
    bounds = corners @ np.linalg.inv(frame @ reduced).T
    i0, j0 = np.floor(bounds.min(axis=0)).astype(np.int64)
    i1, j1 = np.ceil(bounds.max(axis=0)).astype(np.int64)
    if j1 - j0 + 1 > _MAX_SITES:
        raise GeometryLimitError(_LIMIT)
    # Clip each integer row to the strip. Its enclosing index-aligned box
    # can have quadratic area for an oblique trace, even in a square lattice.
    rows = np.arange(j0, j1 + 1, dtype=np.int64)
    lower = np.full(len(rows), i0, dtype=float)
    upper = np.full(len(rows), i1, dtype=float)
    for a, b, lo, hi in zip(u, v, low, high):
        if abs(a) <= np.finfo(float).eps * np.linalg.norm(u):
            continue  # Omitting this constraint only adds extra sites.
        start = (lo - rows * b) / a
        stop = (hi - rows * b) / a
        lower = np.maximum(lower, np.minimum(start, stop))
        upper = np.minimum(upper, np.maximum(start, stop))
    first = np.ceil(np.minimum(lower, i1 + 1)).astype(np.int64)
    last = np.floor(np.maximum(upper, i0 - 1)).astype(np.int64)
    counts = np.maximum(0, last - first + 1)
    size = int(counts.sum())
    if size > _MAX_SITES:
        raise GeometryLimitError(_LIMIT)
    # Repeat counts, unlike scientific indices, use the platform pointer
    # width (32 bits in WASM). They are bounded by size above.
    counts = counts.astype(np.intp)
    offsets = counts.cumsum() - counts
    columns = np.arange(size, dtype=np.int64) + np.repeat(first - offsets, counts)
    indices = np.column_stack((columns, np.repeat(rows, counts))) @ transform.T
    vectors = indices @ basis.T
    return indices, vectors


@dataclass(frozen=True)
class _Envelope:
    """Site i owns [starts[i], starts[i+1]); either neighbor wins a tie."""

    starts: np.ndarray
    indices: np.ndarray
    vectors: np.ndarray
    s: np.ndarray
    q: np.ndarray

    def owner(self, lengths):
        return np.searchsorted(self.starts, lengths, side="right") - 1

    def distance(self, lengths):
        active = self.owner(lengths)
        return np.hypot(lengths - self.s[active], self.q[active])


def _envelope(basis, frame, length):
    """Lower envelope of the lines -2sL + s²+q² after removing common L²."""
    indices, vectors = _translations(basis, frame, length)
    s, q = (vectors @ frame.T).T
    # Equal s: smallest |q|, then signed q. This tie-break also reverses
    # the chosen translation when the boundary endpoints are swapped.
    order = np.lexsort((q, np.abs(q), s))
    keep = []
    starts = []
    for i in order:
        if keep and s[i] == s[keep[-1]]:
            continue
        while keep:
            j = keep[-1]
            # Bisect squared distances without subtracting two large s².
            cut = (s[i] + s[j]) / 2 + (q[i] - q[j]) * (q[i] + q[j]) / (2 * (s[i] - s[j]))
            if cut > starts[-1]:
                break
            keep.pop()
            starts.pop()
        starts.append(cut if keep else -np.inf)
        keep.append(i)
    return _Envelope(np.asarray(starts), indices[keep], vectors[keep], s[keep], q[keep])


def _critical_points(a, b, length):
    """Find all local minima of max(d1,d2), independent of plotting samples.

    Between consecutive nearest-site changes, the two squared distances are
    convex quadratics of equal curvature. Their maximum is minimized at the
    crossing clamped to the interval between their two individual centers.
    A Voronoi boundary is a minimum only if the left piece is decreasing
    and the right piece increasing. Do not count a clipped, descending tail.
    """
    # The guard beyond length tests true endpoint minima (including exact
    # periods at the limit) without introducing an artificial final return.
    guard = 64 * np.finfo(float).eps * length
    stop = length + 4 * guard
    changes = np.concatenate((a.starts, b.starts))
    edges = np.sort(np.r_[0., changes[(changes > 0) & (changes < stop)], stop])
    # Several sites can meet at a Voronoi vertex. Coalesce roundoff-sized
    # ownership intervals so a maximum there cannot become a spurious dip.
    edges = edges[np.r_[np.diff(edges) > guard, True]]
    if len(edges) > _MAX_INTERVALS + 1:
        raise GeometryLimitError(_LIMIT)
    left, right = edges[:-1], edges[1:]
    i, j = a.owner(left), b.owner(left)
    s1, s2, q1, q2 = a.s[i], b.s[j], a.q[i], b.q[j]
    gap = s2 - s1
    cross = (s1 + s2) / 2 + np.divide(
        (q2 - q1) * (q2 + q1), 2 * gap, out=np.zeros_like(gap), where=gap != 0
    )
    optimum = np.clip(cross, np.minimum(s1, s2), np.maximum(s1, s2))
    inside = optimum[(left < optimum) & (optimum < right)]
    corners = left[1:][(optimum[:-1] >= right[:-1]) & (optimum[1:] <= left[1:])]
    minima = np.unique(np.concatenate((inside, corners)))
    minima = np.minimum(minima[minima <= length + guard], length)
    # All breakpoints plus individual distance minima make even narrow
    # returns visible. These samples play no part in detecting matches.
    knots = [left, minima]
    for values in (cross, s1, s2):
        knots.append(values[(left < values) & (values < right)])
    return minima, np.concatenate(knots)


def _step(geometry, indices, subscript):
    """Factor a nonzero translation in the primitive *layer* basis.

    The gcd of its two coefficients counts allowed repeats. Reducing three
    cubic indices alone could silently permit a forbidden centering step.
    """
    count = gcd(*indices)
    half = geometry.basis_half_indices @ (indices // count)
    factor = gcd(*half)
    unit = f"a{subscript}" + ("/2" if factor == 1 else "")
    return count, f"{count} × {unit} [{_indices(half // factor)}]"


def _summary(row):
    """Same compact step and residual readout in both viewers."""
    lines = [
        f"{row['m']} p₁ / ({row['n']} p₂) = {row['ratio']:.9g}",
        f"G1   {row['step1']}",
        f"G2   {row['step2']}",
        f"p₁ = {row['p1']:.8g}   p₂ = {row['p2']:.8g}",
        f"L = {row['length']:.8f}   E = {row['error']:.6g}",
        f"|v₁ − v₂| = {row['separation']:.8g}",
        f"Δt = {row['parallel']:+.7g}   Δn = {row['normal']:+.7g}",
        f"Misfit = {100*row['misfit']:+.7g}%  (G1 − G2)",
    ]
    for g in (1, 2):
        x, y = row[f"v{g}"]
        lines.extend((
            f"G{g}   k = {tuple(row[f'k{g}'])}   d = {row[f'd{g}']:.7g}",
            f"v = ({x:.8g}, {y:.8g})",
            f"s = {row[f's{g}']:.8g}   q = {row[f'q{g}']:+.7g}",
        ))
    return "\n".join(lines)


def _matches(a, b, minima, tolerance, geometries, angular_roundoff):
    first, second = a.owner(minima), b.owner(minima)
    d1, d2 = a.distance(minima), b.distance(minima)
    error = np.maximum(d1, d2)
    # Keep measured residuals. Roundoff near exact periodicity should not
    # make a tolerance of zero reject a return reconstructed by rotation.
    roundoff = 64 * np.finfo(float).eps * np.maximum(1., minima) + angular_roundoff * minima
    allowed = tolerance + roundoff
    valid = ((error <= allowed) & np.any(a.indices[first] != 0, axis=1)
             & np.any(b.indices[second] != 0, axis=1))
    matches = []
    for slot in np.flatnonzero(valid):
        i, j = first[slot], second[slot]
        s1, s2, q1, q2 = map(float, (a.s[i], b.s[j], a.q[i], b.q[j]))
        m, step1 = _step(geometries[0], a.indices[i], "₁")
        n, step2 = _step(geometries[1], b.indices[j], "₂")
        # Keep the actual counts at this minimum (e.g. 10:4, not 5:2).
        # A nonzero nearest translation at positive L has s > 0 because
        # the zero vector competes in the envelope. p is the projection
        # of one row step, even when its normal component is nonzero.
        residual = "≈ 0" if error[slot] <= roundoff[slot] else f"{error[slot]:.4g}"
        row = dict(
            m=m, n=n, p1=s1/m, p2=s2/n, ratio=s1/s2, separation=hypot(s1-s2, q1-q2),
            label=f"{m} ∶ {n} · L {minima[slot]:.6g} · E {residual}",
            length=float(minima[slot]), error=float(error[slot]),
            d1=float(d1[slot]), d2=float(d2[slot]), s1=s1, s2=s2, q1=q1, q2=q2,
            parallel=s1 - s2, normal=q1 - q2, misfit=2 * (s1 - s2) / (s1 + s2),
            v1=a.vectors[i].tolist(), v2=b.vectors[j].tolist(),
            k1=a.indices[i].tolist(), k2=b.indices[j].tolist(),
            step1=step1, step2=step2,
        )
        row["summary"] = _summary(row)
        matches.append(row)
    return matches


def _sample_curve(a, b, knots, max_length):
    """Resolve the rounded bottoms of distance curves after finding minima.

    A long scan can have many lattice periods between regular plot samples.
    Keep every critical point and refine chords with visible curvature. This
    display-only budget never limits the search or drops a detected minimum.
    """
    lengths = np.unique(np.r_[np.linspace(0., max_length, 1201), knots[knots <= max_length]])
    for _ in range(10):
        if len(lengths) >= 60_000:
            break
        mid = (lengths[1:] + lengths[:-1]) / 2
        refine = np.zeros(len(mid), dtype=bool)
        for envelope in (a, b):
            d = envelope.distance(lengths)
            chord = (d[1:] + d[:-1]) / 2
            refine |= chord - envelope.distance(mid) > .0005 * d.max()
        if not refine.any():
            break
        lengths = np.unique(np.r_[lengths, mid[refine]])
    return lengths, a.distance(lengths), b.distance(lengths)


def recurrence(crystal: Bicrystal, angle_deg, deformations, boundary,
               max_length=150., tolerance=.1):
    """Return the sampled E(L) curve and positive local minima within tolerance.

    E(L) = max_g min_k |L t - F_g B_g k|, k in Z². The primitive bases of
    the layers contain only translations of *zero axial displacement*. The
    zero translation participates in each minimum but cannot be a reported
    return. B1→B2 fixes t, and n is the left normal. All lengths use a₀(G1).
    Signed mismatches are G1 minus G2; misfit is a fraction, not a percent.
    Each match reports actual G1:G2 step counts m:n and projected primitive
    row pitches p1,p2. The span ratio is m*p1/(n*p2). The separation of the
    two translated endpoints assumes a coincident starting pair.
    """
    for value in (angle_deg, max_length, tolerance):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("Angle, maximum length and tolerance must be finite real numbers")
    if not 1 <= max_length <= 1000:
        raise ValueError("Maximum length must be between 1 and 1000 a₀")
    if not 0 <= tolerance <= .5:
        raise ValueError("Recurrence tolerance must be between 0 and 0.5 a₀")
    points = np.asarray(boundary, dtype=float)
    if points.shape != (2, 2) or not np.all(np.isfinite(points)):
        raise ValueError("Select two finite boundary points")
    delta = points[1] - points[0]
    norm = np.hypot(*delta)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Select two distinct boundary points")
    t = delta / norm
    frame = np.array([t, [-t[1], t[0]]])
    # When a unit direction is added to a distant B1, rounding the two
    # endpoints can dominate the error in t. Project half an ulp per
    # coordinate onto n and divide by the baseline. Cap this allowance
    # so poorly resolved points never admit a macroscopic mismatch.
    uncertainty = np.array([.5 * (ulp(x) + ulp(y)) for x, y in points.T])
    angular_roundoff = min(1e-12, (np.abs(frame[1]) @ uncertainty) / norm)
    f = np.asarray(deformations, dtype=float)
    if (f.shape != (2, 2, 2)
            or not np.all(np.isfinite(f)) or np.any(np.linalg.det(f) <= 0)):
        raise ValueError("Use two orientation-preserving deformations")
    singular = np.linalg.svd(f, compute_uv=False)
    if singular.min() < 1e-3 or singular.max() > 1e3:
        raise ValueError("Deformation stretches must be between 0.001 and 1000")
    a, b = (_envelope(gradient @ basis, frame, max_length)
            for gradient, basis in zip(f, bases(angle_deg, crystal)))
    minima, knots = _critical_points(a, b, max_length)
    lengths, d1, d2 = _sample_curve(a, b, knots, max_length)
    return dict(
        lengths=lengths.tolist(), d1=d1.tolist(), d2=d2.tolist(),
        error=np.maximum(d1, d2).tolist(),
        matches=_matches(a, b, minima, tolerance, crystal.geometries, angular_roundoff),
        tangent=t.tolist(), normal=frame[1].tolist(),
    )


def recurrence_csv(result):
    """CSV of accepted returns, with vector components in analysis coordinates."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    scalars = ("length", "error", "d1", "d2", "s1", "s2", "q1", "q2",
               "parallel", "normal", "misfit")
    vectors = ("v1", "v2", "k1", "k2")
    steps = ("step1", "step2", "m", "n", "p1", "p2", "ratio", "separation")
    writer.writerow([*scalars, "v1_x", "v1_y", "v2_x", "v2_y", "k1_i", "k1_j", "k2_i", "k2_j",
                     *steps])
    for row in result["matches"]:
        writer.writerow([*(row[key] for key in scalars),
                         *(component for key in vectors for component in row[key]),
                         *(row[key] for key in steps)])
    return output.getvalue()


def recurrence_curve_csv(result):
    """All three sampled distance functions, including rejected minima."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["length", "d1", "d2", "error"])
    writer.writerows(zip(result["lengths"], result["d1"], result["d2"], result["error"]))
    return output.getvalue()
