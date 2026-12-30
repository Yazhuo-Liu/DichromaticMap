"""Finite-band local registry of two cubic tilt-boundary lattices.

The observable is a difference of actual positions, G1 minus G2. No lattice
is fitted, moved or clipped to a grain side. Trace rows and branch shifts
refer to the underlying Bravais lattice, even after local atom moves.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from io import StringIO
from math import gcd, hypot, isclose
from numbers import Integral, Real

import numpy as np

from .boundary import _zone_normals
from .cells import bases
from .crystal import GeometryLimitError, projected_columns
from .displacements import normalize_grain_displacements
from .matching import _spatial_cells


_MAX_SITES = 12_000
_MAX_EDGES = 40_000
_MAX_TESTS = 500_000
_MAX_COMPETITORS = 150_000
_LIMIT = "Registry band too dense. Reduce length, half-width or cutoff, or select one layer."
_EPS = np.finfo(float).eps


def _parameters(angle, deformations, translations, boundary, start, length, width, cutoff, mode):
    for name, value, low, high in (
        ("Angle", angle, -np.inf, np.inf), ("Start", start, -10000, 10000),
        ("Length", length, .01, 1000), ("Half-width", width, .001, 20),
        ("Cutoff", cutoff, .001, 5),
    ):
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high} a₀")
    if mode not in ("mutual", "directed", "ordered"):
        raise ValueError("Select mutual, directed or ordered registry")
    f = np.asarray(deformations, dtype=float)
    if (f.shape != (2, 2, 2) or not np.isfinite(f).all() or np.any(np.linalg.det(f) <= 0)):
        raise ValueError("Provide two orientation-preserving deformations")
    stretches = np.linalg.svd(f, compute_uv=False)
    if stretches.min() < 1e-3 or stretches.max() > 1e3:
        raise ValueError("Deformation stretches must be between 0.001 and 1000")
    shifts = np.zeros((2, 2)) if translations is None else np.asarray(translations, dtype=float)
    points = np.asarray(boundary, dtype=float)
    for name, array in (("translations", shifts), ("boundary", points)):
        if array.shape != (2, 2) or not np.isfinite(array).all() or np.max(abs(array)) > 1e8:
            raise ValueError(f"Provide two finite points within ±1e8 a₀ for {name}")
    delta = points[1] - points[0]
    if hypot(*delta) <= 1e-12:
        raise ValueError("Select two distinct boundary points")
    t = delta / hypot(*delta)
    return f, shifts, points[0], np.array([t, [-t[1], t[0]]])


def _layers(crystal, layer):
    """Compare actual heights in the two canonical axial repeats starting at z=0.

    Even when the periods differ we can identify two *particular* atoms at
    equal z. This makes no claim of equality at other axial repeats.
    """
    if layer is not None and (not isinstance(layer, Integral) or isinstance(layer, bool)
                              or not 0 <= layer < crystal.layer_counts[0]):
        raise ValueError("Select an existing G1 layer or all common heights")
    heights = [np.arange(g.layer_count) * (g.layer_spacing * scale)
               for g, scale in zip(crystal.geometries, crystal.scales)]
    a, b = heights
    first, second = np.nonzero(np.isclose(a[:, None], b[None, :], rtol=64*_EPS, atol=0.))
    pairs = [[int(i), int(j)] for i, j in zip(first, second) if layer is None or i == layer]
    if not pairs:
        raise ValueError("No G2 atom at this G1 height within the two reference axial repeats")
    return pairs


def _row_steps(crystal, lattices, frame, reference):
    """Primitive zero-axial steps in each grain's integer layer basis."""
    steps = []
    returns = []
    for g, (geo, lattice) in enumerate(zip(crystal.geometries, lattices)):
        if reference is not None:
            if not isinstance(reference, dict):
                raise ValueError("Select a recurrence match with integer layer translations")
            k = np.asarray(reference.get(f"k{g+1}"))
            if (k.shape != (2,) or k.dtype.kind not in "iu" or max(map(abs, map(int, k))) > 10**9
                    or not k.any()):
                raise ValueError("Select a recurrence match with nonzero integer layer translations")
            k = k.astype(np.int64)
            v = lattice @ k
            saved = np.asarray(reference.get(f"v{g+1}", v), dtype=float)
            if (saved.shape != (2,) or not np.allclose(v, saved, rtol=1e-11, atol=1e-11)
                    or v @ frame[0] <= 0):
                raise ValueError("Recompute the recurrence for the current grains and GB direction")
            returns.append(v)
        else:
            # Same in-zone Miller cube as the default boundary indexing.
            # Solve h·A k = 0 where A contains the primitive half-indices.
            normals = _zone_normals(geo.axis, 12)
            if not len(normals):
                normals = _zone_normals(geo.axis, 48)
            a, b = (normals @ geo.basis_half_indices).T
            directions = np.column_stack((b, -a))
            s, q = (frame @ lattice @ directions.T)
            order = np.lexsort((np.max(abs(normals), axis=1), np.arctan2(abs(q), abs(s))))
            k = directions[order[0]]
            if s[order[0]] < 0:
                k = -k
        steps.append(k // gcd(*k))
    delta = (frame @ (returns[0] - returns[1])).tolist() if returns else None
    return steps, delta


def _site_rows(geometry, step, layers, indices):
    """Integer row = det(step, site) in a primitive layer basis.

    Use a nondegenerate 2×2 minor and Python integers for the numerator.
    Subtracting the layer origin keeps its fractional offset out of the row.
    """
    basis = geometry.basis_half_indices.astype(np.int64)
    minors = np.cross(basis[:, 0], basis[:, 1])
    pivot = int(np.argmax(abs(minors)))
    i, j = (pivot + 1) % 3, (pivot + 2) % 3
    denom = int(minors[pivot])
    direction = basis @ step
    a, b = int(direction[i]), int(direction[j])
    relative = indices - geometry.layer_offsets_half_indices[layers]
    for r in relative:
        yield (a * int(r[j]) - b * int(r[i])) // denom


def _sites(crystal, g, angle, f, shift, history, origin, frame, start, length, width,
           layer_pairs, step, eps):
    geo = crystal.geometries[g]
    common = {pair[g]: pair[0] for pair in layer_pairs}
    sites = {}
    # Tile long diagonal strips so generating their bounding boxes does
    # not require a mesh proportional to the square of the strip length.
    parts = int(np.ceil(length / max(16., width * 4)))
    for i in range(parts):
        center = origin + (start + length * (i + .5) / parts) * frame[0]
        extent = np.array([length / parts, width * 2]) @ abs(frame) + 2 * eps
        columns = projected_columns(
            *extent, angle, center, f, geo.lattice, geo.axis, shift,
            layers=common, displacements=history, scale=crystal.scales[g],
        )
        s, q = ((columns.positions - origin) @ frame.T).T
        inside = (s >= start - eps) & (s <= start + length + eps) & (abs(q) <= width + eps)
        half = columns.half_indices[inside].astype(np.int64)
        layers = columns.layers[inside]
        if len(half) > _MAX_SITES or np.max(abs(half), initial=0) > 2**53 - 1:
            raise GeometryLimitError(_LIMIT)
        rows = _site_rows(geo, step, layers, half)
        for h, layer, row, idx in zip(half, layers, rows, np.flatnonzero(inside)):
            # Distinct atoms may be moved onto exactly the same position.
            # Deduplicate overlapping tiles by original lattice identity only.
            key = tuple(map(int, h))
            if abs(row) > 2**53 - 1:
                raise GeometryLimitError("Registry row index exceeds the exact integer range")
            sites[key] = dict(
                id=f"G{g+1}[{key[0]},{key[1]},{key[2]}]", grain=g,
                point=columns.positions[idx].tolist(), s=float(s[idx]), q=float(q[idx]),
                layer=int(layer), common=common[int(layer)], row=row, half=list(key),
                z=float(layer * geo.layer_spacing * crystal.scales[g]),
            )
        if len(sites) > _MAX_SITES:
            raise GeometryLimitError(_LIMIT)
    return sorted(sites.values(), key=lambda a: (a["s"], a["half"]))


def _edges(first, second, cutoff, eps):
    """Finite band on both sides, same physical height and closed cutoff."""
    if not first or not second:
        return {}
    c1, c2 = _spatial_cells([p["point"] for p in first], [p["point"] for p in second],
                            cutoff + eps)
    bins = defaultdict(list)
    for j, ((x, y), p) in enumerate(zip(c2, second)):
        bins[p["common"], int(x), int(y)].append(j)
    edges = {}
    trials = 0
    for i, ((x, y), p) in enumerate(zip(c1, first)):
        for u in range(int(x)-1, int(x)+2):
            for v in range(int(y)-1, int(y)+2):
                nearby = bins.get((p["common"], u, v), ())
                trials += len(nearby)
                if trials > _MAX_TESTS:
                    raise GeometryLimitError(_LIMIT)
                for j in nearby:
                    q = second[j]
                    distance = hypot(p["s"] - q["s"], p["q"] - q["q"], p["z"] - q["z"])
                    if distance <= cutoff + eps:
                        edges[i, j] = distance
                        if len(edges) > _MAX_EDGES:
                            raise GeometryLimitError(_LIMIT)
    return edges


def _align(edges):
    """Sparse ordered DP. Each edge is (source rank, target rank) → gain.

    A Fenwick tree stores the best chain ending at any smaller target. All
    edges from the same source query before any update, forbidding reuse of
    either endpoint. Storage is linear in the candidate count.
    """
    ranks = {key: i for i, key in enumerate(sorted({j for i, j in edges}), 1)}
    tree = [None] * (len(ranks) + 1)
    previous = {}

    def better(left, right):
        if left is None or right is None:
            return right if left is None else left
        if isclose(left[0], right[0], rel_tol=64*_EPS, abs_tol=0.):
            best = min(left, right, key=lambda entry: (-entry[1], entry[2]))
            return (*best[:3], True)
        return left if left[0] > right[0] else right

    def prefix(rank):
        best = None
        while rank:
            best = better(best, tree[rank])
            rank -= rank & -rank
        return best

    sources = defaultdict(list)
    for i, j in edges:
        sources[i].append(j)
    for i in sorted(sources):
        pending = []
        for j in sorted(sources[i]):
            before = prefix(ranks[j] - 1)
            previous[i, j] = before[2] if before else None
            score = edges[i, j] + (before[0] if before else 0.)
            count = 1 + (before[1] if before else 0)
            pending.append((score, count, (i, j), bool(before and before[3])))
        for item in pending:
            rank = ranks[item[2][1]]
            while rank < len(tree):
                tree[rank] = better(tree[rank], item)
                rank += rank & -rank
    score, _, edge, ambiguous = prefix(len(ranks))
    chosen = []
    while edge is not None:
        chosen.append(edge)
        edge = previous[edge]
    return score, chosen, ambiguous


def _ordered(first, second, edges, cutoff):
    """Align atoms along each row pair, then align rows within each height.

    Leaving one endpoint unpaired costs cutoff²/2. Thus selecting a pair
    saves cutoff² − distance² relative to leaving both unmatched.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    for (i, j), distance in edges.items():
        a, b = first[i], second[j]
        groups[a["common"]][a["row"], b["row"]][i, j] = max(0., cutoff**2 - distance**2)
    chosen = set()
    ambiguous = False
    for rows in groups.values():
        paths = {key: _align(row) for key, row in rows.items()}
        _, selected, tie = _align({key: path[0] for key, path in paths.items()})
        ambiguous |= tie
        for key in selected:
            chosen.update(paths[key][1])
            ambiguous |= paths[key][2]
    return chosen, ambiguous


def _pair_sites(first, second, edges, cutoff, mode, eps):
    adjacency = [[{} for _ in grain] for grain in (first, second)]
    for (i, j), distance in edges.items():
        adjacency[0][i][j] = adjacency[1][j][i] = distance
    tied_paths = False
    if mode == "ordered":
        selected, tied_paths = _ordered(first, second, edges, cutoff)
    else:
        nearest = [[min(adj.values(), default=np.inf) for adj in grain] for grain in adjacency]
        # Equally near neighbors are real alternatives. In the two nearest
        # modes preserve all of them, including at exact zero separation.
        selected = {(i, j) for (i, j), distance in edges.items()
                    if distance <= nearest[0][i] + eps
                    and (mode == "directed" or distance <= nearest[1][j] + eps)}
    if sum(len(adjacency[0][i]) + len(adjacency[1][j]) for i, j in selected) > _MAX_COMPETITORS:
        raise GeometryLimitError(_LIMIT)
    pairs = []
    used = [set(), set()]
    for i, j in sorted(selected):
        a, b = first[i], second[j]
        used[0].add(i)
        used[1].add(j)
        d = edges[i, j]
        competing = []
        tie = False
        for adj, other, skip in ((adjacency[0][i], second, j), (adjacency[1][j], first, i)):
            for index in sorted(adj):
                if index != skip:
                    competing.append(other[index]["id"])
                    if abs(adj[index] - d) <= eps:
                        tie = True
        dz = a["z"] - b["z"]
        pairs.append(dict(
            s=(a["s"] + b["s"]) / 2, dt=a["s"] - b["s"], dn=a["q"] - b["q"],
            dz=dz, distance=d, p1=a["point"], p2=b["point"],
            vector=[x-y for x, y in zip(a["point"], b["point"])] + [dz],
            id1=a["id"], id2=b["id"], half1=a["half"], half2=b["half"],
            row1=a["row"], row2=b["row"], layer=a["layer"], layer2=b["layer"],
            competing=competing, tie=tie,
        ))
    unmatched = []
    for g, (sites, other) in enumerate(((first, second), (second, first))):
        for i, site in enumerate(sites):
            if i not in used[g]:
                ids = [other[j]["id"] for j in sorted(adjacency[g][i])]
                unmatched.append(dict(**site, competing=ids,
                                      reason="competition" if ids else "outside cutoff"))
    pairs.sort(key=lambda row: (row["s"], row["id1"], row["id2"]))
    return pairs, unmatched, tied_paths


def _unwrap(pairs, k, step, eps):
    """Continue each layer and row pair independently, in increasing s.

    A branch integer translates the *target* G2 atom by a permitted multiple
    of its primitive row step. The nearest continuation is a convention, not
    evidence of a dislocation. No actual atom positions are changed.
    """
    last = {}
    for pair in pairs:
        key = (pair["layer"], pair["row1"], pair["row2"])
        raw = np.array([pair["dt"], pair["dn"]])
        shift = float((raw - last.get(key, raw)) @ step / (step @ step))
        count = round(shift)
        unwrapped = raw - count * step
        last[key] = unwrapped
        branch = [count * int(x) for x in k]
        if max(map(abs, branch)) > 2**53 - 1:
            raise GeometryLimitError("Registry branch exceeds the exact integer range")
        pair.update(ut=float(unwrapped[0]), un=float(unwrapped[1]), branch=branch,
                    branch_tie=bool(abs(abs(shift-count)-.5) * hypot(*step) <= eps))
        pair["label"] = (f"s {pair['s']:.6g}  {pair['id1']} / {pair['id2']}  "
                         f"d {pair['distance']:.6g}" + (" · tie" if pair["tie"] else ""))


def registry(crystal, angle_deg, deformations, boundary, *, translations=None,
             grain_displacements=None, start=0., length=30., width=1., cutoff=.5,
             layer=None, mode="mutual", reference=None):
    """Read-only registry in a closed oriented strip, independent of the view.

    s starts at B1, t points to B2 and n is its left normal. Both endpoints
    must lie in [start,start+length] × [−width,width]. Pair s is the midpoint.
    Distances and G1−G2 components are in G1 a₀. A selected layer is a
    zero-based G1 index. Only atoms at equal physical height in the two
    reference axial repeats are compared. Directed means G1 seeks G2.
    """
    f, shifts, origin, frame = _parameters(
        angle_deg, deformations, translations, boundary, start, length, width, cutoff, mode)
    histories = normalize_grain_displacements(grain_displacements)
    regional = any(op["bounds"] is not None for history in histories for op in history)
    if regional and reference is not None:
        raise ValueError("A uniform recurrence cannot translate regional moves. Clear the reference.")
    layers = _layers(crystal, layer)
    lattices = [gradient @ basis for gradient, basis in zip(f, bases(angle_deg, crystal))]
    steps, delta = _row_steps(crystal, lattices, frame, reference)
    start, length, width, cutoff = map(float, (start, length, width, cutoff))
    end = start + length
    band = origin + np.array([[start, -width], [end, -width], [end, width], [start, width]]) @ frame
    eps = 64 * _EPS * max(1., abs(start), abs(end), width, np.max(abs(band)), np.max(abs(shifts)))
    first, second = [
        _sites(crystal, g, sign*float(angle_deg)/2, f[g], shifts[g], histories[g],
               origin, frame, start, length, width, layers, steps[g], eps)
        for g, sign in enumerate((1, -1))
    ]
    edges = _edges(first, second, cutoff, eps)
    pairs, unmatched, tied = _pair_sites(first, second, edges, cutoff, mode, eps)
    _unwrap(pairs, steps[1], frame @ lattices[1] @ steps[1], eps)
    periods = [geo.axial_period * scale for geo, scale in zip(crystal.geometries, crystal.scales)]
    lines = [f"{len(pairs)} pairs · {len(unmatched)} unmatched · {len(edges)} candidates",
             f"G1−G2 · {len(layers)} common heights · {sum(p['tie'] for p in pairs)} ties"]
    if not isclose(*periods, rel_tol=64*_EPS):
        lines.append("Axial periods differ. Equal z in the two reference repeats only.")
    if tied:
        lines.append("Ordered alignment has equally optimal alternatives.")
    if regional:
        lines.append("Regional moves included. Branches refer to the uniform lattice.")
    if delta is not None:
        lines.append(f"Fixed pair after A: Δ(t,n) = ({delta[0]:+.7g}, {delta[1]:+.7g}) a₀")
    return dict(summary="\n".join(lines), mode=mode, pairs=pairs, unmatched=unmatched,
                band=band.tolist(), tangent=frame[0].tolist(), normal=frame[1].tolist(),
                start=start, length=length, width=width, cutoff=cutoff,
                site_counts=[len(first), len(second)], candidate_count=len(edges),
                layer_pairs=layers, axial_periods=periods, ordered_tie=tied,
                row_steps=[k.tolist() for k in steps], reference_delta=delta)


def registry_csv(result):
    """One row per accepted pair or unmatched atom, with original half-indices."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    components = ("dt", "dn", "dz", "distance", "ut", "un")
    writer.writerow(["status", "mode", "s", *components, "branch_i", "branch_j",
                     "tie", "branch_tie", "competing", "reason",
                     *(f"{name}{g}" for g in (1, 2)
                       for name in ("id", "layer", "row", "x", "y", "half_h", "half_k", "half_l")),
                     "reference_dt", "reference_dn"])
    delta = result["reference_delta"] or ["", ""]
    for pair in result["pairs"]:
        endpoints = [value for g in ("1", "2") for value in
                     (pair["id"+g], pair["layer" if g == "1" else "layer2"], pair["row"+g],
                      *pair["p"+g], *pair["half"+g])]
        writer.writerow(["pair", result["mode"], pair["s"], *(pair[k] for k in components),
                         *pair["branch"], pair["tie"], pair["branch_tie"],
                         " | ".join(pair["competing"]), "", *endpoints, *delta])
    for site in result["unmatched"]:
        endpoints = [[""] * 8, [""] * 8]
        endpoints[site["grain"]] = [site["id"], site["layer"], site["row"],
                                    *site["point"], *site["half"]]
        writer.writerow(["unmatched", result["mode"], site["s"], *([""] * 10),
                         " | ".join(site["competing"]), site["reason"],
                         *endpoints[0], *endpoints[1], *delta])
    return output.getvalue()
