"""Independent lattice arithmetic and real-space checks for primary closure."""

from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement, product
import json

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.primary import _minimum_sums, _splits, primary
from dichromatic_map.recurrence import recurrence


IDENTITY = np.array([np.eye(2)] * 2)
HORIZONTAL = [[0, 0], [1, 0]]


def _atoms(lattice):
    """Conventional cubic point set around the origin in half-indices."""
    points = np.array(list(product(range(-2, 3), repeat=3)))
    if lattice == "SC":
        keep = np.all(points % 2 == 0, axis=1)
    elif lattice == "BCC":
        keep = np.all(points % 2 == points[:, :1] % 2, axis=1)
    else:
        keep = points.sum(axis=1) % 2 == 0
    return points[keep]


def _shortest(lattice):
    atoms = _atoms(lattice)
    norm2 = np.sum(atoms**2, axis=1)
    return [tuple(v) for v in atoms[norm2 == norm2[norm2 > 0].min()]]


def _signature(terms):
    return tuple(sorted((v, count) for v, count in terms.items() if count))


@pytest.mark.parametrize("lattice", ["SC", "FCC", "BCC"])
def test_all_minimum_shortest_perfect_sums_against_exhaustive_multisets(lattice):
    vectors = _shortest(lattice)
    seen = set()
    for n in range(5):
        oracle = defaultdict(set)
        for terms in combinations_with_replacement(vectors, n):
            half = tuple(sum(values) for values in zip(*terms)) if terms else (0, 0, 0)
            if half not in seen:
                oracle[half].add(_signature(Counter(terms)))
        for half, expected in oracle.items():
            actual = [_signature(row) for row in _minimum_sums(lattice, half)]
            assert len(actual) == len(expected)
            assert set(actual) == expected
        seen.update(oracle)


@pytest.mark.parametrize("axis,hkl", [
    ([1, 1, 0], [1, -1, 1]), ([1, 1, 0], [3, -3, 1]),
    ([1, 1, 1], [1, 0, -1]), ([-1, 2, 3], [1, -1, 1]),
])
def test_fcc_split_reactions_against_all_pairs_of_shortest_translations(axis, hkl):
    z, h = np.array(axis), np.array(hkl)
    assert z @ h == 0
    vectors = _shortest("FCC")
    for parent in vectors:
        expected = set()
        if z @ parent and h @ parent:
            for edge, rest in product(vectors, repeat=2):
                if z @ edge or h @ rest or not np.array_equal(np.add(edge, rest), parent):
                    continue
                assert h @ edge == h @ parent
                assert z @ rest == z @ parent
                expected.add(_signature(Counter((edge, rest))))
        actual = {_signature(r) for r in _splits({parent: 1}, z, h)}
        assert actual == expected


def _check_actual_lines(plane, g, geo, linear, shift, origin, t, length, half):
    """Build a real line through two allowed atoms at each occupied level.

    The two intersections are solved in spatial coordinates, independently
    of the inverse-transpose covectors used to generate the plane stacks.
    """
    h = np.array(plane["hkl"])
    segments = [s for s in plane["segments"] if s["grain"] == g]
    if h @ geo.axis_indices:
        assert not segments
        assert all(plane[key][g] is None for key in ("counts", "factors", "intersections"))
        return
    atoms = _atoms(geo.lattice)
    levels = atoms @ h
    dh = levels[levels > 0].min()
    assert np.all(levels % dh == 0)
    assert plane["factors"][g] == 2 / dh
    assert plane["counts"][g] == int(h @ half) // dh
    # Every integer multiple of this site is also an allowed occupied site.
    atom = atoms[levels == dh][0]
    point = linear @ (atom / 2)
    direction = linear @ np.cross(geo.axis_indices, h)
    system = np.column_stack([t, -direction])
    n = np.array([-t[1], t[0]])
    # Bound the integer levels by the four corners of the band.
    corners = np.array([origin + s*t + q*n for s, q in product((0, length), (-1, 1))])
    level = np.linalg.solve(np.column_stack([point, direction]), (corners - shift).T)[0]
    expected = set(range(int(np.ceil(level.min())), int(np.floor(level.max()))+1))
    assert {segment["index"] for segment in segments} == expected
    hits = {}
    for index in expected:
        s, _ = np.linalg.solve(system, shift + index * point - origin)
        if 0 < s <= length:
            hits[index] = s
    assert plane["intersections"][g] == len(hits)
    for segment in segments:
        index = segment["index"]
        for end in segment["ends"]:
            offset = end - shift - index * point
            assert abs(offset @ [-direction[1], direction[0]]) < 1e-10
            v = end - origin
            s, q = t @ v, n @ v
            assert -1e-11 <= s <= length + 1e-11 and abs(q) <= 1 + 1e-11
            assert min(abs(s), abs(s-length), abs(abs(q)-1)) < 1e-10
        if index in hits:
            assert segment["s"] == pytest.approx(hits[index], abs=1e-11)
            np.testing.assert_allclose(segment["hit"], origin + hits[index]*t, atol=1e-11)
        else:
            assert segment["s"] is None and segment["hit"] is None


def _check_surplus(plane):
    hits = [[line for line in plane["segments"] if line["grain"] == g and line["hit"] is not None]
            for g in range(2)]
    a, b = sorted(hits, key=len)
    assert not any(line["extra"] for line in a)
    short = sorted(line["s"] for line in a)
    kept = sorted(line["s"] for line in b if not line["extra"])
    assert len(kept) == len(short)

    def cost(values):
        return sum((x-y)**2 for x, y in zip(short, values))

    best = min(map(cost, combinations(sorted(line["s"] for line in b), len(short))))
    assert cost(kept) == pytest.approx(best, abs=1e-11)


@pytest.mark.parametrize("lattice,axis,scale", [
    ("SC", "-1 2 3", 1.), ("FCC", "110", 1.), ("BCC", "111", 1.),
    ("BCC", "-1 2 3", 1.), (("FCC", "BCC"), ("110", "111"), 1.1),
])
def test_occupied_stacks_hits_and_surplus_under_shear_and_shifts(lattice, axis, scale):
    crystal = bicrystal(lattice, axis, scale)
    f = np.array([[[1., .18], [-.1, .97]], [[1.07, -.15], [.08, .92]]])
    origin, t = np.array([.31, -.27]), np.array([.8, -.6])
    boundary = [origin, origin+t]
    angle = 18.25
    translations = np.array([[.16, -.14], [-.12, .27]])
    shifts = np.array([[-.05, .04], [.23, -.11]])
    history = [[dict(delta=item.tolist())] for item in shifts]
    match = recurrence(crystal, angle, f, boundary, 12., .5)["matches"][1]
    checked = 0
    for family in ("100", "110", "111", "112"):
        result = primary(crystal, angle, f, boundary, match, family=family,
                         translations=translations, grain_displacements=history)
        json.dumps(result, allow_nan=False)
        if not crystal.homophase:
            assert result["closure"] is result["frank_bilby"] is result["residual"] is None
            assert not result["solutions"]
        for plane in result["planes"]:
            checked += 1
            for g, geo in enumerate(crystal.geometries):
                phi = np.deg2rad((1 - 2*g) * angle / 2)
                rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
                linear = crystal.scales[g] * f[g] @ rotation @ geo.frame[:, :2].T
                half = geo.basis_half_indices @ match[f"k{g+1}"]
                _check_actual_lines(plane, g, geo, linear, translations[g] + shifts[g],
                                    origin, t, match["length"], half)
            if crystal.homophase:
                assert plane["net"] == plane["counts"][1] - plane["counts"][0]
                _check_surplus(plane)
            else:
                assert plane["net"] is None
                assert not any(s["extra"] for s in plane["segments"])
    assert checked


@pytest.mark.parametrize("direction", [1, -1])
def test_crossings_exclude_the_origin_and_include_the_end(direction):
    c = bicrystal("SC", "001")
    line = [[0, 0], [direction, 0]]
    match = recurrence(c, 0., IDENTITY, line, 4., 0.)["matches"][-1]
    result = primary(c, 0., IDENTITY, line, match, family="100", translations=[[0, 0], [.2, 0]])
    planes = {tuple(p["hkl"]): p for p in result["planes"]}
    parallel = planes[0, 1, 0]
    assert parallel["intersections"] == [0, 0]
    assert all(row["s"] is None for row in parallel["segments"])
    normal = planes[1, 0, 0]
    assert normal["counts"] == [4*direction, 4*direction]
    for g, first in enumerate([1, .2 if direction == 1 else .8]):
        hits = sorted(line["s"] for line in normal["segments"]
                      if line["grain"] == g and line["hit"] is not None)
        np.testing.assert_allclose(hits, first + np.arange(4))


def test_too_many_planes_are_rejected_and_truncated_sums_still_close():
    c = bicrystal("SC", "001")
    match = recurrence(c, 0., IDENTITY, HORIZONTAL, 1000, 0.)["matches"][-1]
    with pytest.raises(ValueError, match="Too many planes"):
        primary(c, 0., IDENTITY, HORIZONTAL, match, family="100")
    # One-dimensional mismatch of 300 a0, distributed among BCC body diagonals.
    c = bicrystal("BCC", "001")
    f = np.array([np.eye(2), .5 * np.eye(2)])
    match = recurrence(c, 0., f, HORIZONTAL, 300, 0.)["matches"][-1]
    result = primary(c, 0., f, HORIZONTAL, match, family="100")
    assert result["truncated"] and len(result["solutions"]) == 256
    for sol in result["solutions"]:
        closure = sum(item["count"] * np.array(item["half"]) for item in sol["terms"])
        np.testing.assert_array_equal(closure, [600, 0, 0])
