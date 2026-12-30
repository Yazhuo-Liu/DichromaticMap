"""Independent cubic point-group and centering checks on GB symmetry cells."""

from itertools import permutations, product
import json

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.recurrence import recurrence
from dichromatic_map.symmetry_cells import symmetry_cells


IDENTITY = np.array([np.eye(2)] * 2)


def _frame(axis):
    z = axis / np.linalg.norm(axis)
    x = np.cross([0, 0, 1] if any(axis[:2]) else [0, 1, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x)])


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _maps(axes, directions, offset):
    frames = [_frame(z) for z in axes]
    u, v = [frame @ h for frame, h in zip(frames, directions)]
    angle = np.degrees(np.arctan2(_cross(u, v), u @ v)) + offset
    theta = np.deg2rad(angle/2)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return float(angle), [rot @ frames[0], rot.T @ frames[1]]


def _cubic_operations(axis, target, source):
    """Signed permutations of the 3D conventional axes fixing the tilt line."""
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            q = np.eye(3, dtype=int)[list(order)] * np.array(signs)[:, None]
            if np.any(np.cross(q @ axis, axis)):
                continue
            yield target @ q @ source.T


def _oracle(axes, maps, first, exchange):
    """A common spatial isometry must occur in both independent cubic lists."""
    result = set()
    for i, j in ([(0, 1), (1, 0)] if exchange else [(0, 1)]):
        a = list(_cubic_operations(axes[0], maps[0], maps[i]))
        b = list(_cubic_operations(axes[1], maps[1], maps[j]))
        for one, two in product(a, b):
            if np.max(abs(one - two)) > 1e-10:
                continue
            second = np.array([one @ first[i], two @ first[j]])
            areas = [_cross(u, v) for u, v in zip(first, second)]
            if min(map(abs, areas)) < 1e-10 or areas[0] * areas[1] < 0:
                continue
            result.add(tuple(np.round(second.ravel(), 9)))
    return result


def _allowed(lattice, half):
    if lattice == "FCC":
        return sum(half) % 2 == 0
    if lattice == "BCC":
        return len(set(half % 2)) == 1
    return not any(half % 2)


def _area_per_site(lattice, axis):
    """Primitive area = volume per atom / occupied axial layer spacing."""
    heights = [np.dot(axis, h) for h in map(np.array, product(range(-2, 3), repeat=3))
               if _allowed(lattice, h)]
    spacing = min(h for h in heights if h > 0) / (2 * np.linalg.norm(axis))
    return 1 / ({"SC": 1, "FCC": 4, "BCC": 2}[lattice] * spacing)


def _check_cell(candidate, crystal, axes, maps, first, reference):
    vertices = np.array(candidate["vertices"])
    assert vertices.shape == (2, 4, 2)
    distances = np.linalg.norm(vertices[0] - vertices[1], axis=1)
    assert candidate["sources"] == ["CSL" if d < 1e-10 else "symmetry" for d in distances]
    assert candidate["eligible"] and max(distances) < .1
    assert candidate["label"] and candidate["summary"]
    np.testing.assert_allclose(vertices[:, 0], 0., atol=1e-11)
    np.testing.assert_allclose(vertices[:, 1], first, atol=1e-11)
    second = vertices[:, 3]
    np.testing.assert_allclose(vertices[:, 2], first + second, atol=1e-11)
    signed = []
    for g, (axis, matrix, scale) in enumerate(zip(axes, maps, crystal.scales)):
        half = 2 * vertices[g] @ matrix / scale
        nearest = np.rint(half).astype(int)
        np.testing.assert_allclose(half, nearest, atol=1e-11)
        for site in nearest:
            assert _allowed(crystal.lattices[g], site)
            assert axis @ site == 0
        key = f"k{g+1}"
        step = np.asarray(candidate[key])
        assert step.shape == (2,) and step.dtype.kind in "iu"
        np.testing.assert_array_equal(crystal.geometries[g].basis_half_indices @ step, nearest[3])
        det = _cross(reference[key], step)
        signed.append(det)
        primitive_area = _area_per_site(crystal.lattices[g], axis) * scale**2
        area = _cross(first[g], second[g])
        assert area / primitive_area == pytest.approx(det)
        assert candidate["atoms"][g] == abs(det)
    assert signed[0] * signed[1] > 0
    return tuple(np.round(second.ravel(), 9))


def _exercise(crystal, axes, directions, offset, expected_count):
    axes = np.array(axes)
    directions = np.array(directions)
    angle, maps = _maps(axes, directions, offset)
    first = np.array([matrix @ d * scale for matrix, d, scale in
                      zip(maps, directions, crystal.scales)])
    assert np.linalg.norm(first[0] - first[1]) < .05
    # The target is the midpoint of two equal-length near translations.
    # Its two endpoint errors have opposite signs along the left normal.
    edge = first.mean(axis=0)
    boundary = [[0., 0.], edge.tolist()]
    matches = recurrence(crystal, angle, IDENTITY, boundary, 20., .05)["matches"]
    reference = min(matches, key=lambda match: abs(match["length"] - np.linalg.norm(edge)))
    np.testing.assert_allclose([reference["v1"], reference["v2"]], first, atol=1e-11)
    expected = _oracle(axes, maps, first, crystal.homophase)
    assert len(expected) == expected_count
    result = symmetry_cells(crystal, angle, IDENTITY, boundary, reference)
    json.dumps(result, allow_nan=False)
    assert isinstance(result["message"], str)
    observed = [_check_cell(row, crystal, axes, maps, first, reference)
                for row in result["candidates"]]
    assert len(observed) == len(set(observed))
    assert set(observed) == expected
    assert all(tuple(-np.asarray(edge)) in expected for edge in expected)


@pytest.mark.parametrize("lattice", ["SC", "FCC", "BCC"])
@pytest.mark.parametrize("offset", [0., .05])
@pytest.mark.parametrize("axis,first,second,count", [
    ((0, 0, 1), (8, 1, 0), (7, 4, 0), 6),
    ((1, 1, 0), (-4, 4, 1), (-2, 2, 5), 2),
    ((1, 1, 1), (7, 0, -7), (5, 3, -8), 10),
    ((1, 1, 2), (-5, 3, 1), (-5, -1, 3), 2),
    ((-1, 2, 3), (3, -3, 3), (5, 1, 1), 0),
])
def test_all_and_only_shared_or_exchange_operations(lattice, offset, axis, first, second, count):
    _exercise(bicrystal(lattice, axis), [axis, axis], [first, second], offset, count)


@pytest.mark.parametrize("lattices,axes,directions,scale,count", [
    # No exchange, even when the selected translations agree exactly.
    (("SC", "BCC"), ((1, 1, 0), (1, 1, 0)), ((-4, 4, 1), (-2, 2, 5)), 1., 0),
    (("SC", "FCC"), ((0, 0, 1), (0, 0, 1)), ((8, 1, 0), (7, 4, 0)), 1., 2),
    (("SC", "BCC"), ((0, 0, 1), (1, 0, 0)), ((3, 1, 0), (0, 3, 1)), 1., 6),
    (("FCC", "BCC"), ((1, 1, 1), (1, 1, 1)), ((7, 0, -7), (10, 6, -16)), .5, 4),
    (("FCC", "FCC"), ((1, 1, 0), (1, 1, 0)), ((-4, 4, 1), (-4, 4, 10)), .5, 0),
])
def test_heterophase_or_different_axes_use_shared_operations_only(lattices, axes, directions,
                                                                scale, count):
    _exercise(bicrystal(lattices, axes, scale), axes, directions, 0., count)


@pytest.mark.parametrize("reverse", [False, True])
def test_accidental_rectangular_layer_does_not_supply_a_cubic_mirror(reverse):
    # SC [125] has orthogonal layer translations [-2 1 0] and [-1 -2 1].
    # Their mirrors preserve the 2D layer. No signed permutation other than
    # ±I preserves [125], so they cannot be shared cubic symmetries.
    axes = [(0, 0, 1), (1, 2, 5)]
    first = [[38., 22.], [17*np.sqrt(5), 9*np.sqrt(6)]]
    if reverse:
        axes.reverse()
        first.reverse()
    c = bicrystal("SC", axes)
    boundary = [[0., 0.], np.mean(first, axis=0)]
    reference, = recurrence(c, 0., IDENTITY, boundary, 46., .05)["matches"]
    np.testing.assert_allclose([reference["v1"], reference["v2"]], first)
    result = symmetry_cells(c, 0., IDENTITY, boundary, reference)
    assert not result["candidates"]
