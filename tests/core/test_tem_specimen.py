"""Finite-thickness columns agree with independent explicit cubic atom slabs."""

from collections import defaultdict
from itertools import product

import numpy as np
import pytest

from dichromatic_map.crystal import bicrystal, get_geometry
from dichromatic_map import tem_specimen as tem


def make_specimen(**options):
    values = dict(crystal=bicrystal("SC", "100"), lattice_constant=2., angle_deg=0.,
                  width=4., height=3., center=(.13, -.17), thickness_angstrom=5.47)
    values.update(options)
    return tem.build_projected_specimen(**values)


def weighted_projection(value):
    result = defaultdict(int)
    for xy, weight, grain in zip(value.positions_angstrom, value.weights, value.grain_ids):
        result[(int(grain), *np.round(xy, 8))] += int(weight)
    return dict(result)


def rotation(angle):
    radians = np.deg2rad(angle)
    return np.array([[np.cos(radians), -np.sin(radians)],
                     [np.sin(radians), np.cos(radians)]])


def explicit_slab(*, crystal, lattice_constant, angle_deg, width, height,
                  center, thickness_angstrom, display_rotation_deg=0.,
                  deformations=None, translations=None, grain_displacements=None,
                  selected=(0,)):
    """Enumerate conventional cubic unit cells in 3D, not planar phases."""
    bases = {
        "SC": [[0, 0, 0]],
        "BCC": [[0, 0, 0], [.5, .5, .5]],
        "FCC": [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]],
    }
    cells = np.asarray(list(product(range(-8, 9), repeat=3)), dtype=float)
    deform = np.tile(np.eye(2), (2, 1, 1)) if deformations is None else deformations
    translate = np.zeros((2, 2)) if translations is None else translations
    histories = [[], []] if grain_displacements is None else grain_displacements
    result = defaultdict(int)
    for grain in selected:
        geometry = get_geometry(crystal.lattices[grain], crystal.axes[grain])
        cubic = (cells[:, None, :] + np.asarray(bases[geometry.lattice])[None, :, :]).reshape(-1, 3)
        model = cubic @ geometry.frame * crystal.scales[grain]
        z = model[:, 2] * lattice_constant
        z[np.abs(z) < 1e-12] = 0
        model = model[(z >= 0) & (z < thickness_angstrom)]
        xy = model[:, :2] @ rotation((1 - 2 * grain) * angle_deg / 2).T
        xy = xy @ np.asarray(deform[grain]).T + translate[grain]
        for operation in histories[grain]:
            bounds = operation["bounds"]
            mask = np.ones(len(xy), dtype=bool) if bounds is None else (
                (xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[1]) &
                (xy[:, 1] >= bounds[2]) & (xy[:, 1] <= bounds[3])
            )
            xy[mask] += operation["delta"]
        displayed = xy @ rotation(display_rotation_deg).T - center
        half = np.array([width, height]) / 2
        displayed = displayed[np.all((displayed >= -half) & (displayed < half), axis=1)]
        for point in (displayed + half) * lattice_constant:
            result[(grain, *np.round(point, 8))] += 1
    return dict(result)


@pytest.mark.parametrize("lattice", ["SC", "BCC", "FCC"])
@pytest.mark.parametrize("axis", ["100", "110", "111", "112", "1 -1 3"])
def test_phase_weights_equal_explicit_3d_crystal(lattice, axis):
    kwargs = dict(crystal=bicrystal(lattice, axis), lattice_constant=2., angle_deg=17.,
                  width=4., height=3., center=(.13, -.17), thickness_angstrom=5.47,
                  display_rotation_deg=31.)
    result = tem.build_projected_specimen(**kwargs)
    assert weighted_projection(result) == explicit_slab(**kwargs)
    assert result.metadata["atom_count"] == sum(weighted_projection(result).values())
    assert result.metadata["all_axial_layers"] is True
    assert np.all(result.positions_angstrom >= 0)
    assert np.all(result.positions_angstrom < result.size_angstrom)


def test_conventional_sc_fcc_bcc_site_counts_and_half_open_view():
    for lattice, expected in (("SC", 18), ("BCC", 30), ("FCC", 60)):
        result = make_specimen(crystal=bicrystal(lattice, "100"), width=2, height=3,
                               center=(1, 1.5), thickness_angstrom=5)
        assert result.metadata["atom_count"] == expected
        assert np.all(result.positions_angstrom >= 0)
        assert np.all(result.positions_angstrom < [4, 6])


@pytest.mark.parametrize("angle", [0, 90, 180, 270, -90, 360])
def test_rotated_half_open_crop_has_no_duplicate_upper_face_atoms(angle):
    result = make_specimen(lattice_constant=1, width=2, height=2, center=(1, 1),
                           thickness_angstrom=1, display_rotation_deg=angle)
    assert result.metadata["atom_count"] == 4
    points = sorted(map(tuple, np.round(result.positions_angstrom, 12)))
    assert points == [(0., 0.), (0., 1.), (1., 0.), (1., 1.)]


def test_thickness_top_surface_is_exclusive_without_fractional_atoms():
    for thickness, count in ((2., 1), (np.nextafter(2., 0.), 1),
                             (np.nextafter(2., np.inf), 2), (4., 2), (4.01, 3)):
        result = make_specimen(width=.4, height=.4, center=(0, 0), thickness_angstrom=thickness)
        assert result.weights.tolist() == [count]
        assert result.metadata["atom_count"] == count


def test_heterophase_uses_each_grains_period_and_lattice_constant_once():
    kwargs = dict(crystal=bicrystal(("FCC", "BCC"), ("110", "111"), .8),
                  lattice_constant=3.59, angle_deg=9., width=3.2, height=2.4,
                  center=(.13, -.17), thickness_angstrom=9.57, display_rotation_deg=-23.)
    for grain in (0, 1):
        result = tem.build_projected_specimen(**kwargs, source=f"grain{grain + 1}", elements=("Ni", "Fe"))
        assert weighted_projection(result) == explicit_slab(**kwargs, selected=(grain,))
        assert set(result.atomic_numbers.tolist()) == {28 if grain == 0 else 26}
        assert result.metadata["lattice_constants_angstrom"] == [3.59, 3.59 * .8]


def test_deformation_affine_and_local_shifts_match_true_atom_positions():
    kwargs = dict(crystal=bicrystal("FCC", "110"), lattice_constant=2.4, angle_deg=23.,
                  width=3.7, height=2.3, center=(.13, -.17), thickness_angstrom=8.19,
                  display_rotation_deg=27.,
                  deformations=[[[1.03, .07], [-.02, .98]], [[1, 0], [0, 1]]],
                  translations=[[.3, -.1], [0, 0]],
                  grain_displacements=[[{"delta": [.15, -.2], "bounds": None},
                                         {"delta": [.4, .1], "bounds": [-1, 0, -.6, 1.2]}], []])
    result = tem.build_projected_specimen(**kwargs)
    assert weighted_projection(result) == explicit_slab(**kwargs)


@pytest.mark.parametrize("arrangement", [1, 2])
def test_boundary_uses_complementary_half_planes_and_single_owner_on_interface(arrangement):
    options = dict(width=4, height=4, center=(0, 0), thickness_angstrom=4,
                   elements=("Ni", "Fe"))
    one = make_specimen(**options)
    both = make_specimen(**options, source="boundary", boundary=[[-1, 0], [1, 0]], arrangement=arrangement)
    assert both.metadata["atom_count"] == one.metadata["atom_count"] == 32
    assert both.metadata["column_count"] == 16
    y = both.positions_angstrom[:, 1] / 2 - 2
    assert np.all(both.grain_ids[y == 0] == 0)
    if arrangement == 1:
        assert np.all(y[both.grain_ids == 0] >= 0)
        assert np.all(y[both.grain_ids == 1] < 0)
    else:
        assert np.all(y[both.grain_ids == 0] <= 0)
        assert np.all(y[both.grain_ids == 1] > 0)
    assert np.all(both.atomic_numbers[both.grain_ids == 0] == 28)
    assert np.all(both.atomic_numbers[both.grain_ids == 1] == 26)


def test_boundary_is_evaluated_in_model_axes_before_display_rotation():
    base = make_specimen(width=3, height=3, center=(0, 0), source="boundary",
                         boundary=[[-1, 0], [1, 0]], display_rotation_deg=90.)
    # Model y >= 0 becomes display x <= 0. Interface atoms are owned by G1.
    x = base.positions_angstrom[:, 0] / 2 - 1.5
    assert np.all(x[base.grain_ids == 0] <= 1e-12)
    assert np.all(x[base.grain_ids == 1] > 0)


def test_shifted_atoms_enter_the_view_without_losing_stationary_overlaps():
    moves = [[{"delta": [-1_000_000, 0], "bounds": [999999.9, 1000000.1, -.1, .1]}], []]
    result = make_specimen(width=.4, height=.4, center=(0, 0), thickness_angstrom=4,
                           grain_displacements=moves)
    assert result.metadata["column_count"] == 2
    assert result.metadata["atom_count"] == 4
    np.testing.assert_allclose(result.positions_angstrom, [[.4, .4], [.4, .4]])
    assert result.weights.tolist() == [2, 2]


def test_empty_view_is_an_empty_specimen_not_a_fabricated_atom():
    result = make_specimen(width=.1, height=.1, center=(.25, .25))
    assert result.positions_angstrom.shape == (0, 2)
    assert result.weights.shape == (0,)
    assert result.metadata["atom_count"] == 0


@pytest.mark.parametrize("bad", [
    {"lattice_constant": 0}, {"lattice_constant": True}, {"width": "4"}, {"height": np.inf},
    {"width": 10**1000},
    {"center": [False, 0]}, {"thickness_angstrom": -1}, {"thickness_angstrom": 1001},
    {"angle_deg": -1}, {"display_rotation_deg": np.nan}, {"source": "overlay"},
    {"elements": ["Ni"]}, {"elements": ["NotAnElement", "Fe"]}, {"elements": "Ni"},
    {"source": "boundary"}, {"source": "boundary", "boundary": [[0, 0], [0, 0]]},
    {"source": "boundary", "boundary": [[0, 0], [True, 1]]}, {"arrangement": True},
    {"deformations": [[[-1, 0], [0, 1]], [[1, 0], [0, 1]]]},
    {"deformations": [[[1, 0], [0, 0]], [[1, 0], [0, 1]]]},
    {"translations": [[np.nan, 0], [0, 0]]},
])
def test_invalid_inputs_fail_explicitly(bad):
    with pytest.raises(ValueError):
        make_specimen(**bad)


def test_atom_budget_is_checked_without_allocating_a_three_dimensional_slab(monkeypatch):
    monkeypatch.setattr(tem, "MAX_TEM_ATOMS", 10)
    with pytest.raises(ValueError, match="weighted atoms"):
        make_specimen()
    with pytest.raises(ValueError, match="one column"):
        make_specimen(lattice_constant=.001, thickness_angstrom=10)


def test_column_budget_is_checked(monkeypatch):
    monkeypatch.setattr(tem, "MAX_TEM_COLUMNS", 2)
    with pytest.raises(ValueError, match="projected columns"):
        make_specimen()


def test_numeric_precision_and_generation_limits_remain_explicit():
    with pytest.raises(ValueError, match="resolve this field"):
        make_specimen(center=(1e20, 0), width=.01)
    with pytest.raises(ValueError, match="candidate columns"):
        make_specimen(width=1e8, height=1e8)


def test_element_table_is_complete_and_does_not_infer_chemistry():
    assert len(tem.ELEMENT_SYMBOLS) == 118
    assert tem.atomic_number("H") == 1
    assert tem.atomic_number("Ni") == 28
    assert tem.atomic_number("Og") == 118
    with pytest.raises(ValueError):
        tem.atomic_number(28)
