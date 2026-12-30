"""Secondary reference-group oracles from cubic lattice points, without Bézout reduction."""

from fractions import Fraction as Q
from itertools import product
from math import gcd
from types import SimpleNamespace

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.crystal import get_geometry
from dichromatic_map.recurrence import recurrence
from dichromatic_map.secondary import _surface_generator, secondary


def _allowed(lattice, point):
    """Membership in conventional cubic coordinates, in units of a/2."""
    if lattice == "SC":
        return all(x % 2 == 0 for x in point)
    if lattice == "FCC":
        return sum(point) % 2 == 0
    return len(set(x % 2 for x in point)) == 1


def _primitive(lattice, direction):
    w = np.array(direction, dtype=np.int64) // gcd(*direction)
    return w if _allowed(lattice, w) else 2*w


def _rectangle(lattice, axis, row):
    """Direct enumeration of the half-open cell spanned by row H and axis Z."""
    h, z = _primitive(lattice, row), _primitive(lattice, axis)
    assert h @ z == 0
    corners = np.array([np.zeros(3, dtype=int), h, z, h+z])
    ranges = [range(lo, hi+1) for lo, hi in zip(corners.min(axis=0), corners.max(axis=0))]
    normal = np.cross(h, z)
    levels = {}
    for site in product(*ranges):
        if not _allowed(lattice, site) or normal @ site:
            continue
        x = Q(int(h @ site), int(h @ h))
        y = Q(int(z @ site), int(z @ z))
        if 0 <= x < 1 and 0 <= y < 1:
            assert y not in levels
            levels[y] = x
    return h, z, levels


@pytest.mark.parametrize("lattice", ["SC", "FCC", "BCC"])
@pytest.mark.parametrize("axis,row", [
    ((0, 0, 1), (1, 2, 0)), ((1, 1, 0), (-1, 1, 2)), ((1, 1, 1), (1, 1, -2)),
    ((1, 1, 2), (-1, -1, 1)),
    ((-1, 2, 3), (5, 1, 1)), ((1, -1, 3), (3, -3, -2)),
    ((2, 3, 5), (5, 5, -5)), ((1, 2, 3), (3, 6, -5)),
])
def test_entire_generator_orbit_is_exactly_the_occupied_cubic_cosets(lattice, axis, row):
    geo = get_geometry(lattice, axis)
    for direction in (row, tuple(-x for x in row)):
        h, z, levels = _rectangle(lattice, axis, direction)
        plane = np.cross(h, z)
        plane //= gcd(*plane)
        step = SimpleNamespace(geometry=geo, half=7*h, count=7, plane=plane)
        j, alpha = _surface_generator(step)
        assert 0 <= alpha < 1
        assert j == len(levels)
        assert {Q(i, j): (i * alpha) % 1 for i in range(j)} == levels


def _relative_levels(left, right, ratio):
    """All common heights in one common axial period, or just zero."""
    if ratio is None:
        return {Q(0): (Q(0), Q(0))}
    a, b = ratio.numerator, ratio.denominator
    first = {layer+i: x for i in range(a) for layer, x in left.items()}
    second = {(layer+i)*ratio: x for i in range(b) for layer, x in right.items()}
    return {z: (first[z], second[z]) for z in first.keys() & second.keys()}


def _shortest_relative_shift(levels, m, n):
    """Enumerate both traces over one full reference repeat, including translates."""
    differences = {Q(1)}
    for x, y in levels.values():
        for i, j in product(range(m), range(n)):
            differences.add(((x+i)/m - (y+j)/n) % 1)
    return min(differences - {Q(0)})


def _check_witness(result, cells, scale, expected):
    u, v = map(Q, result["witness"])
    m, n = result["counts"]
    assert u/m - v/n == expected
    for (h, z, _), x, a in zip(cells, (u, v), (1., scale)):
        # Rebuild each individual *material* translation and test all
        # conventional centering conditions, without using the generators.
        height = result["height"] / (np.linalg.norm(z)*a/2)
        y = Q(height).limit_denominator(4096)
        assert float(y) == pytest.approx(height, abs=1e-12)
        point = [x*int(i) + y*int(j) for i, j in zip(h, z)]
        assert all(w.denominator == 1 for w in point)
        yield tuple(int(w) for w in point)


@pytest.mark.parametrize("lattices,axes,rows,scale,ratio,m,n", [
    # The ratio is the exact physical Z2/Z1, independent of the surface steps.
    (("FCC", "FCC"), ((1, 1, 0), (1, 1, 0)), ((1, -1, 0), (1, -1, -2)), 1., Q(1), 2, 3),
    (("SC", "BCC"), ((1, 1, 0), (1, 1, 0)), ((1, -1, 0), (1, -1, 1)), 1., Q(1), 3, 5),
    (("SC", "FCC"), ((1, 1, 1), (1, 1, 1)), ((1, -2, 1), (1, 1, -2)), 1., Q(1), 2, 3),
    (("SC", "FCC"), ((1, 1, 2), (1, 1, 2)), ((1, 1, -1), (1, 1, -1)), 1., Q(1, 2), 2, 3),
    (("FCC", "BCC"), ((1, -2, 3), (-3, 2, 1)), ((1, 2, 1), (1, 1, 1)), 1.25, Q(5, 2), 4, 3),
    (("FCC", "SC"), ((1, 0, 0), (1, 2, 2)), ((0, 1, 1), (-2, 1, 0)), 1.5, Q(9, 2), 1, 2),
    (("SC", "SC"), ((1, 1, 0), (1, 1, 1)), ((1, -1, 0), (1, -2, 1)), 1., None, 2, 3),
    (("SC", "SC"), ((1, 1, 3), (1, 1, 3)), ((3, 3, -2), (-3, -3, 2)), 1., Q(1), 2, 3),
])
def test_relative_reference_spacing_and_witness_by_rational_enumeration(
        lattices, axes, rows, scale, ratio, m, n):
    c = bicrystal(lattices, axes, scale)
    cells = [_rectangle(*args) for args in zip(lattices, axes, rows)]
    levels = _relative_levels(cells[0][2], cells[1][2], ratio)
    # Test fixtures use exact known tangential periods 8/m and 8/n.
    # The deformation acts in xy, so this never changes the z cosets.
    gradients = []
    for (h, z, _), geo, count, a in zip(cells, c.geometries, (m, n), c.scales):
        vector = a * (h @ geo.frame[:, :2]) / 2
        length = np.linalg.norm(vector)
        x, y = vector / length
        gradients.append(np.diag([8 / (count * length), 1.]) @ [[x, y], [-y, x]])
    line = [[0., 0.], [1., 0.]]
    # A multiple of an elementary return must give the same relative group.
    match = recurrence(c, 0., gradients, line, 25., 0.)["matches"][-1]
    for mode in ("strict", "relative"):
        result = secondary(c, 0., gradients, line, match, mode=mode)
        assert result["multiple"] == 3 and result["counts"] == [m, n]
        assert result["period"] == pytest.approx(8.)
        if ratio is None:
            assert result["height_steps"] == [0, 0] and result["axial_note"]
        else:
            height = min((h for h in levels if h > 0), default=Q(ratio.numerator))
            j1, j2 = (len(cell[2]) for cell in cells)
            assert result["height_steps"] == [j1*height, j2*height/ratio]
        if mode == "strict":
            assert result["height"] == 0.
        active = levels if mode == "relative" else {Q(0): levels[Q(0)]}
        expected = _shortest_relative_shift(active, m, n)
        assert result["factor"] == 1 / expected
        assert result["b"] == pytest.approx(8 * float(expected))
        sites = list(_check_witness(result, cells, scale, expected))
        assert all(_allowed(lattice, site) for lattice, site in zip(lattices, sites))
