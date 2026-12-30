"""Crystallographic oracles for the desktop and browser guide overlay."""

from math import gcd

import numpy as np
import pytest

from dichromatic_map import bicrystal, crystal
from dichromatic_map.guides import GUIDE_FAMILIES, crystal_guides, zone_traces


@pytest.mark.parametrize("axis,counts", [
    ("110", (1, 1, 2, 2)), ("0 -2 2", (1, 1, 2, 2)),
    ("001", (2, 2, 0, 0)), ("111", (0, 3, 0, 3)), ("112", (0, 1, 1, 0)),
    ("2 3 5", (0, 0, 1, 0)), ("3 5 7", (0, 0, 0, 1)), ("1 2 6", (0, 0, 0, 0)),
])
def test_zone_law_excludes_inclined_planes_and_merges_antipodes(axis, counts):
    z = np.array(crystal.parse_axis(axis))
    traces = zone_traces(axis)
    assert GUIDE_FAMILIES == ("100", "110", "111", "112")
    assert tuple(sum(t.family == f for t in traces) for f in GUIDE_FAMILIES) == counts
    assert zone_traces(-z) == traces
    assert len({t.uvw for t in traces}) == len(traces)
    for trace in traces:
        assert sorted(map(abs, trace.hkl)) == sorted(map(int, trace.family))
        assert z @ trace.hkl == z @ trace.uvw == np.dot(trace.hkl, trace.uvw) == 0
        assert gcd(*trace.uvw) == 1
        assert next(x for x in trace.uvw if x) > 0


def angle(vector):
    theta = np.degrees(np.arctan2(vector[1], vector[0]))
    return (theta + 90) % 180 - 90


@pytest.mark.parametrize("lattice", crystal.SUPPORTED_LATTICES)
def test_110_signed_angles_and_index_labels(lattice):
    guides = crystal_guides(bicrystal(lattice, "110"), 0, [np.eye(2)] * 2)
    expected = {
        "(0 0 1)": ("[1 −1 0]", 0),
        "(1 −1 0)": ("[0 0 1]", -90),
        "(1 −1 1)": ("[1 −1 −2]", 54.735610317245346),
        "(1 −1 −1)": ("[1 −1 2]", -54.735610317245346),
        "(1 −1 2)": ("[1 −1 −1]", 35.264389682754654),
        "(1 −1 −2)": ("[1 −1 1]", -35.264389682754654),
    }
    assert len(guides) == 12
    for guide in guides:
        direction, degrees = expected[guide["plane"]]
        assert guide["direction"] == direction
        assert angle(guide["vector"]) == pytest.approx(degrees, abs=1e-12)


def test_001_diagonals_and_sigma3_twin_trace():
    square = crystal_guides(bicrystal("BCC", "001"), 0, [np.eye(2)] * 2)
    diagonals = sorted(angle(g["vector"]) for g in square if g["grain"] == 0 and g["family"] == "110")
    np.testing.assert_allclose(diagonals, [-45, 45], atol=1e-12)
    theta = next(p.angle_deg for p in crystal.csl_presets("110") if p.sigma == 3)
    guides = crystal_guides(bicrystal("FCC", "110"), theta, [np.eye(2)] * 2)
    vertical = [(g["grain"], g["plane"]) for g in guides if abs(g["vector"][0]) < 1e-12]
    assert vertical == [(0, "(1 −1 1)"), (1, "(1 −1 −1)")]


def test_heterophase_guides_perpendicular_to_deformed_reciprocal_normals():
    pair = bicrystal(("FCC", "BCC"), ("110", "111"), 2.87/3.59)
    deformations = [[[1.012, .035], [-.01, .97]], [[1., .25], [0., 1.]]]
    guides = crystal_guides(pair, 22, deformations)
    for grain in (0, 1):
        basis = crystal.crystal_vector_coordinates(
            [0, 0, 0], (1 - 2 * grain) * 11, deformations[grain],
            pair.lattices[grain], pair.axes[grain], scale=pair.scales[grain],
        ).lattice_basis
        subset = [g for g in guides if g["grain"] == grain]
        assert len(subset) == 6
        for guide in subset:
            hkl = [int(x) for x in guide["plane"][1:-1].replace("−", "-").split()]
            normal = np.linalg.solve(basis.T, hkl)
            assert abs(normal[2]) < 1e-12
            assert abs(normal[:2] @ guide["vector"]) < 1e-12
            assert np.linalg.norm(guide["vector"]) == pytest.approx(1)
            assert grain == 0 or guide["family"] in ("110", "112")


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.diag([1, -1]), [[1, np.nan], [0, 1]]])
def test_guides_reject_invalid_deformation(bad):
    with pytest.raises(ValueError):
        crystal_guides(bicrystal(), 0, [np.eye(2), bad])
