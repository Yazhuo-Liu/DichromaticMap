"""Experimental plane counts and candidate primary Burgers-vector sums.

Integer plane advances use each actual lattice translation, while a straight
GB segment of length L normally ends *between* those two translations.
G2 minus G1 fixes the circuit convention. This is a reference closure budget,
not a Burgers circuit around a measured core.
"""

from collections import Counter
import csv
from io import StringIO
from itertools import product
from math import ceil, floor

import numpy as np

from .boundary import _plane_indices
from .guides import _indices, family_planes
from .motif import read_motif

_MAX_LINES = 2000
_MAX_SOLUTIONS = 256


def _multiplicity(lattice, h):
    """Number of occupied plane intervals per unit change in primitive h·x."""
    if lattice == "FCC":
        return 1 if all(v % 2 for v in h) else 2
    if lattice == "BCC":
        return 1 if sum(h) % 2 == 0 else 2
    return 1


def _stack(motif, g, h, multiple, budget):
    """Clip actual occupied levels to [0,L] × [−1,1]. Count hits on (0,L]."""
    step = motif.steps[g]
    covector = (multiple * np.array(h)) @ step.inverse
    phase = float(covector @ (motif.origin - motif.shifts[g]))
    ds, dn = float(covector @ motif.t), float(covector @ motif.n)
    length = motif.length
    span = ds * length
    tol = 64 * np.finfo(float).eps * max(1., abs(phase), abs(span), abs(dn))
    first = ceil(phase + min(0., span) - abs(dn) - tol)
    last = floor(phase + max(0., span) + abs(dn) + tol)
    if last - first + 1 > budget:
        raise ValueError("Too many planes to draw. Choose a shorter return or a lower-index family.")
    lines = []
    for level in range(first, last + 1):
        diff = level - phase
        if abs(span) <= tol:
            s0, s1 = 0., length
        else:
            ends = sorted(((diff - abs(dn)) / ds, (diff + abs(dn)) / ds))
            s0, s1 = max(0., ends[0]), min(length, ends[1])
        if abs(dn) <= tol:
            # Trace normal parallel to t, so s is constant across the band.
            x = np.clip(diff / ds, 0., length)
            points = [(x, -1.), (x, 1.)]
        elif s1 <= s0:
            continue
        else:
            points = [(x, np.clip((diff - x * ds) / dn, -1., 1.)) for x in (s0, s1)]
        hit, s = None, None
        if abs(span) > tol and tol < diff * np.sign(ds) <= abs(span) + tol:
            s = min(length, diff / ds)
            hit = (motif.origin + s * motif.t).tolist()
        lines.append(dict(grain=g, index=level, s=s, hit=hit, extra=False, ends=[
            (motif.origin + x * motif.t + y * motif.n).tolist() for x, y in points
        ]))
    return lines


def _mark_surplus(segments):
    """One minimum-squared-separation monotone pairing of actual intersections.

    Match every member of the shorter list. Mark surplus positions only as
    candidates. At ties prefer the earlier match. Never infer a core here.
    """
    short, long = sorted((
        sorted((line for line in segments if line["grain"] == g and line["hit"] is not None),
               key=lambda line: line["s"]) for g in (0, 1)
    ), key=len)
    gap = len(long) - len(short)
    if gap:
        # For short[i], long[i+j] is feasible exactly when 0 <= j <= gap.
        x = np.array([line["s"] for line in long])
        back = np.empty((len(short), gap + 1), dtype=np.int32)
        cost = np.zeros(gap + 1)
        for i, line in enumerate(short):
            cost = cost + (x[i:i+gap+1] - line["s"]) ** 2
            best = np.minimum.accumulate(cost)
            changes = np.r_[True, cost[1:] < best[:-1]]
            back[i] = np.maximum.accumulate(np.where(changes, np.arange(gap + 1), 0))
            cost = best
        for item in long:
            item["extra"] = True
        j = gap
        for i in reversed(range(len(short))):
            j = back[i, j]
            long[i + j]["extra"] = False


def _planes(crystal, motif, family):
    seed = _plane_indices(family)
    groups = [set(family_planes(step.geometry.axis_indices, seed)) for step in motif.steps]
    planes = []
    budget = _MAX_LINES
    for h in sorted(set.union(*groups)):
        counts, factors, hits = [None] * 2, [None] * 2, [None] * 2
        segments = []
        for g, step in enumerate(motif.steps):
            if h not in groups[g]:
                continue
            factor = _multiplicity(step.geometry.lattice, h)
            factors[g] = factor
            counts[g] = factor * int(step.half @ h) // 2
            lines = _stack(motif, g, h, factor, budget)
            budget -= len(lines)
            hits[g] = sum(line["hit"] is not None for line in lines)
            segments.extend(lines)
        net = None
        if crystal.homophase:
            net = counts[1] - counts[0]
            _mark_surplus(segments)
        c1, c2 = (f"{i:+d}" if i is not None else "—" for i in counts)
        label = f"({_indices(h)})  {c1} / {c2}"
        if net is not None:
            label += f"  Δ {net:+d}"
        planes.append(dict(label=label, hkl=list(h), counts=counts, factors=factors, net=net,
                           intersections=hits, segments=segments))
    return planes


def _minimum_sums(lattice, half):
    """All minimum-count sums of shortest perfect translations in a/2 units.

    For FCC the lower bound is max(max |h_i|, sum |h_i| / 2).
    If the sum bound is tight no component cancels. Otherwise each vector
    uses the dominant axis, leaving one slot with arbitrary sign. For BCC
    each step uses all three axes and the two remaining sign margins specify
    a 2×2 contingency table. SC has independent axis translations.
    """
    order = sorted(range(3), key=lambda i: -abs(half[i]))
    signs = [1 if v >= 0 else -1 for v in half]
    a, b, c = (abs(half[i]) for i in order)

    def vec(*values):
        out = [0, 0, 0]
        for axis, value in zip(order, values):
            out[axis] = signs[axis] * value
        return tuple(out)

    if lattice == "SC":
        yield {vec(2, 0, 0): a//2, vec(0, 2, 0): b//2, vec(0, 0, 2): c//2}
    elif lattice == "BCC":
        u, v = (a + b)//2, (a + c)//2
        for both in range(max(0, u + v - a), min(u, v) + 1):
            yield {vec(1, 1, 1): both, vec(1, 1, -1): u - both,
                   vec(1, -1, 1): v - both, vec(1, -1, -1): a - u - v + both}
    elif a <= b + c:
        yield {vec(1, 1, 0): (a+b-c)//2, vec(1, 0, 1): (a+c-b)//2, vec(0, 1, 1): (b+c-a)//2}
    else:
        for k in range(b, a-c+1, 2):
            yield {vec(1, 1, 0): (k+b)//2, vec(1, -1, 0): (k-b)//2,
                   vec(1, 0, 1): (a-k+c)//2, vec(1, 0, -1): (a-k-c)//2}


def _splits(terms, axis, plane):
    """FCC reaction hypotheses. Resolve one mixed carrier at a time into a
    pure edge step carrying its plane advance plus a step in the chosen plane.
    Enumerate combinations of these reactions without adding arbitrary dipoles.
    """
    perfect = [v for v in product((-1, 0, 1), repeat=3) if sum(map(abs, v)) == 2]
    reactions = []
    for parent in terms:
        if axis @ parent == 0 or not np.dot(parent, plane):
            continue
        for edge in perfect:
            rest = tuple(x-y for x, y in zip(parent, edge))
            if axis @ edge == 0 and rest in perfect and np.dot(rest, plane) == 0:
                reactions.append((parent, edge, rest))

    def expand(i, current, changed):
        if i == len(reactions):
            if changed:
                yield current
            return
        parent, edge, rest = reactions[i]
        for amount in range(current[parent] + 1):
            updated = current.copy()
            updated[parent] -= amount
            updated[edge] += amount
            updated[rest] += amount
            yield from expand(i+1, updated, changed or bool(amount))

    yield from expand(0, Counter(terms), False)


def _solutions(motif, half, anchor):
    geo = motif.steps[0].geometry
    plane = motif.steps[anchor].plane
    axis = geo.axis_indices
    solutions, seen = [], set()

    def append(terms, kind):
        key = tuple(sorted((v, n) for v, n in terms.items() if n))
        if key in seen:
            return
        seen.add(key)
        rows, lines = [], []
        for v, n in key:
            role = ("in-plane" if np.dot(v, plane) == 0 else
                    "edge, plane advance" if axis @ v == 0 else "mixed, plane advance")
            axial = float((axis @ v) / (2 * np.linalg.norm(axis)))
            rows.append(dict(half=list(v), count=n, role=role, axial=axial))
            lines.append(f"{n} × ½[{_indices(v)}]  {role}  b_z={axial:+.5g}")
        total = sum(n for _, n in key)
        label = f"{len(solutions)+1} · {kind} · {total} vectors"
        solutions.append(dict(label=label, terms=rows, detail="\n".join(lines) or "Zero net closure."))

    minimal = []
    for terms in _minimum_sums(geo.lattice, half):
        append(terms, "Minimum count")
        if len(solutions) > _MAX_SOLUTIONS:
            break
        minimal.append({v: n for v, n in terms.items() if n})
    if geo.lattice == "FCC":
        for terms in minimal:
            for expanded in _splits(terms, axis, plane):
                append(expanded, "FCC split")
                if len(solutions) > _MAX_SOLUTIONS:
                    return solutions[:_MAX_SOLUTIONS], True
    return solutions[:_MAX_SOLUTIONS], len(solutions) > _MAX_SOLUTIONS


def primary(crystal, angle_deg, deformations, boundary, reference, *, family="111", anchor=0,
            translations=None, grain_displacements=None):
    """Plane advances, Frank–Bilby closure and candidate perfect-vector sums."""
    motif = read_motif(crystal, angle_deg, deformations, boundary, reference, anchor,
                       translations, grain_displacements)
    planes = _planes(crystal, motif, family)
    info = [f"L = {motif.length:.8g} a₀ · occupied intervals G1 / G2",
            *(p["label"] for p in planes)]
    if not planes:
        info.append("No in-zone member. Try another family.")
    info.append("Marks show unpaired crossings on the GB, not identified cores.")
    closure, fb, residual = None, None, None
    solutions, truncated = [], False
    if crystal.homophase:
        first, second = motif.steps
        half = tuple(map(int, second.half - first.half))
        closure = np.array(half) / 2
        fb = (second.inverse - first.inverse) @ (motif.length * motif.t)
        residual = closure - fb
        solutions, truncated = _solutions(motif, half, anchor)
        values = " ".join(f"{x:+.7g}" for x in fb)
        info.extend((
            "G2 − G1 · common cubic reference (a₀)",
            f"Discrete ½[{_indices(half)}]",
            f"Frank–Bilby [{values}]",
            f"‖Discrete‖ {np.linalg.norm(closure):.7g} · ‖FB‖ {np.linalg.norm(fb):.7g}",
            f"Closure difference ‖Δ‖ = {np.linalg.norm(residual):.6g}",
            f"Anchor G{anchor+1} ({_indices(motif.steps[anchor].plane)})",
            "Perfect-vector hypotheses only. No unique defect assignment.",
        ))
        if truncated:
            info.append(f"Showing the first {_MAX_SOLUTIONS} decompositions.")
        closure, fb, residual = closure.tolist(), fb.tolist(), residual.tolist()
    else:
        info.append("Distinct reference crystals. Counts only, no assumed lattice correspondence.")
    return dict(summary="\n".join(info), planes=planes, closure=closure, frank_bilby=fb,
                residual=residual, solutions=solutions, truncated=truncated,
                anchor=anchor, anchor_plane=list(motif.steps[anchor].plane), length=motif.length)


def primary_csv(result):
    """One record per plane, clipped segment, closure or decomposition term."""
    output = StringIO(newline="")
    fields = ("record", "L", "h", "k", "l", "G1", "G2", "net", "factor1", "factor2",
              "hits1", "hits2", "grain", "level", "s_hit", "surplus", "solution", "count",
              "x", "y", "z", "role", "axial", "anchor_grain", "truncated")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()

    def record(name, **values):
        writer.writerow(dict(record=name, L=result["length"], anchor_grain=result["anchor"]+1,
                             truncated=result["truncated"], **values))

    for p in result["planes"]:
        h, k, l = p["hkl"]
        record("intervals", h=h, k=k, l=l, G1=p["counts"][0], G2=p["counts"][1], net=p["net"],
               factor1=p["factors"][0], factor2=p["factors"][1],
               hits1=p["intersections"][0], hits2=p["intersections"][1])
        for line in p["segments"]:
            record("plane", h=h, k=k, l=l, grain=line["grain"]+1, level=line["index"],
                   s_hit=line["s"], surplus=int(line["extra"]))
    for name in ("closure", "frank_bilby", "residual"):
        if result[name] is not None:
            x, y, z = result[name]
            record(name, x=x, y=y, z=z)
    h, k, l = result["anchor_plane"]
    for i, sol in enumerate(result["solutions"], 1):
        for term in sol["terms"]:
            x, y, z = (u/2 for u in term["half"])
            record("candidate", h=h, k=k, l=l, solution=i, count=term["count"],
                   x=x, y=y, z=z, role=term["role"], axial=term["axial"])
    return output.getvalue()
