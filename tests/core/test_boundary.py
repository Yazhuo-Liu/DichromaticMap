"""Crystallographic oracles for GB indexing in the analysis frame."""

import json

import numpy as np
import pytest

from dichromatic_map.boundary import boundary_options, index_boundary
from dichromatic_map.crystal import bicrystal, rotation_matrix_2d

IDENTITY = np.array([np.eye(2)] * 2)
FCC = bicrystal()


def test_all_four_pairs_asymmetric_22_deg_without_snapping():
    # An unrotated (h -h l) trace has slope sqrt(2)*h/l in this zone.
    options = boundary_options(FCC, 22, IDENTITY, "families", family1="｛111｝", family2="{331}")
    assert len(options) == len({tuple(o["planes"]) for o in options}) == 4
    first = options[0]
    assert first["planes"] == ["(1 −1 1)", "(3 −3 1)"]
    expected = np.degrees(np.arctan(2*np.sqrt(2)/7)) - 22
    assert first["gap"] == pytest.approx(expected, abs=1e-12)
    assert all(abs(o["gap"]) > 20 for o in options[1:])
    for vector, offsets in zip([first["middle"], *first["vectors"]],
                               [[expected/2, -expected/2], [0, -expected], [expected, 0]]):
        result = index_boundary(FCC, 22, IDENTITY, [[0., 0.], vector])
        nearest = [g["candidates"][0] for g in result["grains"]]
        assert [p["plane"] for p in nearest] == first["planes"]
        assert [p["direction"] for p in nearest] == ["[1 −1 −2]", "[1 −1 −6]"]
        np.testing.assert_allclose([p["deviation"] for p in nearest], offsets, atol=1e-12)
        np.testing.assert_allclose([p["repeat"] for p in nearest], np.sqrt([6, 38])/2)
        json.dumps([result, options], allow_nan=False)


def test_selected_pair_alignment_reindexes_both_signed_planes_and_preserves_periods():
    options = boundary_options(FCC, 22., IDENTITY, "families")
    alpha, beta = np.degrees(np.arctan([np.sqrt(2), 3*np.sqrt(2)]))
    for option, expected in zip(options[:2], [beta - alpha, 180 - beta - alpha]):
        target = option["alignment"]
        assert target["angle"] == pytest.approx(expected, abs=1e-12)
        assert not target["reason"]
        start = np.array([2.7, -1.1])
        line = [start, start + target["vector"]]
        result = index_boundary(FCC, target["angle"], IDENTITY, line)
        best = [grain["candidates"][0] for grain in result["grains"]]
        assert [item["plane"] for item in best] == option["planes"]
        np.testing.assert_allclose([item["deviation"] for item in best], 0., atol=1e-12)
        np.testing.assert_allclose([item["repeat"] for item in best], np.sqrt([6, 38])/2)
        again = boundary_options(FCC, target["angle"], IDENTITY, "families")[0]
        assert again["planes"] == option["planes"] and again["gap"] == 0
        assert again["alignment"]["angle"] == target["angle"]

    # Reflecting a negative target into [0, 90] would change the pair.
    for option in options[2:]:
        target = option["alignment"]
        assert target["angle"] is None and target["vector"] is None
        assert "0–90°" in target["reason"]


def test_alignment_uses_the_allowed_line_branch_even_if_the_bisector_is_perpendicular():
    pair = bicrystal(axis="123")
    option, = boundary_options(pair, 0., IDENTITY, "families", family1="111", family2="210")
    target = option["alignment"]
    assert option["gap"] < 0
    assert target["angle"] == pytest.approx(180 + option["gap"])
    assert abs(np.dot(target["vector"], option["middle"])) < 1e-12
    result = index_boundary(pair, target["angle"], IDENTITY, [[0., 0.], target["vector"]])
    for grain, plane in zip(result["grains"], option["planes"]):
        assert grain["candidates"][0]["plane"] == plane
        assert abs(grain["candidates"][0]["deviation"]) < 1e-12

    # At exactly 90° both branches exist, leading to different GB lines.
    options = boundary_options(pair, 90., IDENTITY, "families", family1="210", family2="210")
    assert [o["alignment"]["angle"] for o in options] == [0., 180.]
    for option in options:
        np.testing.assert_allclose(option["middle"], option["alignment"]["vector"], atol=1e-12)


def test_heterophase_alignment_respects_axis_limits_and_preserves_both_frames():
    pair = bicrystal(("FCC", "BCC"), ("110", "111"), .83)
    options = boundary_options(pair, 24.7, IDENTITY, "families", family1="552", family2="651")
    target = options[0]["alignment"]
    assert target["angle"] == pytest.approx(24.741444612891055, abs=1e-12)
    assert options[1]["alignment"]["angle"] is None  # maximum 30°
    assert options[2]["alignment"]["angle"] < 24.7
    for g, hkl in enumerate(([5, -5, 2], [6, -5, -1])):
        normal = pair.geometries[g].frame[:, :2].T @ hkl
        turned = rotation_matrix_2d((.5 - g) * target["angle"]) @ normal
        assert abs(turned @ target["vector"]) < 1e-12

    wide = bicrystal(("FCC", "BCC"), ("123", "124"))
    options = boundary_options(wide, 337., IDENTITY, "families", family1="210", family2="210")
    assert options[0]["alignment"]["angle"] == 360.


def test_preview_with_shear_keeps_traces_but_cannot_apply_a_rigid_gap_correction():
    gradients = IDENTITY.copy()
    gradients[1, 0, 1] = .2
    saved = gradients.copy()
    options = boundary_options(FCC, 22., gradients, "families")
    assert len(options) == 4
    for option in options:
        assert option["alignment"]["angle"] is None and option["alignment"]["vector"] is None
        assert "unstrained" in option["alignment"]["reason"]
    np.testing.assert_array_equal(gradients, saved)


def test_perpendicular_traces_keep_both_bisectors_and_merge_antipodes():
    square = bicrystal(axis="001")
    choices = boundary_options(square, 0, IDENTITY, "families", family1="100", family2="200")
    assert [o["gap"] for o in choices] == pytest.approx([0, 0, -90, 90, -90, 90])
    assert np.dot(choices[2]["middle"], choices[3]["middle"]) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("axis,cos_theta,planes,length", [
    ("110", 1/3, ["(1 −1 1)", "(1 −1 −1)"], np.sqrt(6)/2),   # Sigma 3
    ("110", 7/9, ["(2 −2 1)", "(2 −2 −1)"], np.sqrt(18)/2),  # Sigma 9
    ("001", 4/5, ["(3 −1 0)", "(3 1 0)"], np.sqrt(10)/2),    # Sigma 5
])
def test_exact_symmetric_fcc_boundaries(axis, cos_theta, planes, length):
    theta = np.degrees(np.arccos(cos_theta))
    c = bicrystal(axis=axis)
    for line in ([[5, -3], [5, 4]], [[5, 4], [5, -3]]):
        indexed = index_boundary(c, theta, IDENTITY, line)
        for g, item in enumerate(indexed["grains"]):
            best = item["candidates"][0]
            assert best["plane"] == planes[g]
            assert abs(best["deviation"]) < 1e-12
            assert best["repeat"] == pytest.approx(length)


def test_inclination_and_single_plane_same_line_non_csl():
    v = boundary_options(FCC, 22, IDENTITY, "plane", grain=0, plane="(0 0 −2)")[0]["middle"]
    angle = boundary_options(FCC, 22, IDENTITY, "inclination", inclination=-169)[0]["middle"]
    np.testing.assert_allclose(angle, np.negative(v))
    result = index_boundary(FCC, 22, IDENTITY, [[0, 0], angle])
    assert result["inclination"] == pytest.approx(11)
    g2 = result["grains"][1]["candidates"]
    assert g2[0]["plane"] == "(2 −2 7)" and g2[0]["direction"] == "[7 −7 −4]"
    assert g2[0]["deviation"] == pytest.approx(-0.00171367445)
    assert g2[0]["repeat"] == pytest.approx(np.sqrt(114)/2)
    assert any(p["plane"] == "(0 0 1)" for p in g2)


@pytest.mark.parametrize("lattice,factor", [("SC", 1), ("FCC", 0.5), ("BCC", 1)])
def test_shortest_layer_preserving_translation_by_centering(lattice, factor):
    item = index_boundary(bicrystal(lattice), 0, IDENTITY, [[0, 0], [4, 0]])["grains"][0]
    assert item["candidates"][0]["repeat"] == pytest.approx(np.sqrt(2)*factor)


def test_sheared_heterophase_g2_material_normal_and_repeat():
    c = bicrystal(("FCC", "BCC"), ("110", "111"), .8)
    gradients = np.array([[[1., -.1], [0., 1.]], [[1.01, .19], [.04, .99]]])
    original = gradients.copy()
    basis = c.geometries[1].frame[:, :2]
    rot = rotation_matrix_2d(-11)
    # (1 -1 0) in zone [111]. BCC [1 1 -2] has mixed parity, so
    # a/2 [1 1 -2] is forbidden. Pull the measured normal back to material space.
    direct = gradients[1] @ rot @ basis.T @ [1, 1, -2]
    normal = np.linalg.solve(gradients[1].T, rot @ basis.T @ [1, -1, 0])
    v = boundary_options(c, 22, gradients, "plane", grain=1, plane="1 -1 0")[0]["middle"]
    assert abs(normal @ v) < 1e-12
    g2 = index_boundary(c, 22, gradients, [[0, 0], v])["grains"][1]
    assert abs(np.dot(g2["normal"], [1, -1, 0])) == pytest.approx(np.sqrt(2))
    assert g2["candidates"][0]["repeat"] == pytest.approx(.8*np.linalg.norm(direct))
    np.testing.assert_array_equal(gradients, original)


def test_low_cutoff_may_have_no_in_zone_candidate():
    result = index_boundary(bicrystal(axis="126"), 0, IDENTITY, [[0, 0], [1, 0]], 1)
    assert not result["grains"][0]["candidates"]


@pytest.mark.parametrize("mode,kwargs", [
    ("plane", {"plane": "111"}), ("plane", {"plane": "0 0 0"}), ("plane", {"grain": -1}),
    ("plane", {"plane": "1.5 -1.5 0"}), ("families", {"family2": "123"}),
    ("inclination", {"inclination": np.nan}), ("inclination", {"inclination": None}),
])
def test_invalid_input_rejected(mode, kwargs):
    with pytest.raises(ValueError):
        boundary_options(FCC, 22, IDENTITY, mode, **kwargs)


@pytest.mark.parametrize("line,limit", [([[0, 0], [0, 0]], 12), ([[0, 0], [np.nan, 1]], 12),
                                         ([[0, 0], [0, 1]], 49), ([], 2)])
def test_invalid_line_or_limit_rejected(line, limit):
    with pytest.raises(ValueError):
        index_boundary(FCC, 22, IDENTITY, line, limit)
