"""Layer-zero symmetry completion of a GB return, including shifted and strained states."""

import json

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.completion import cell_completion_candidates
from dichromatic_map.crystal import rotation_matrix_2d
from dichromatic_map.recurrence import recurrence
from dichromatic_map.symmetry_cells import symmetry_cells


I = np.stack([np.eye(2)] * 2)


def _example():
    # Angle bisector for (3 -3 -1) / (1 -1 -1), independent of the indexer.
    phi = -(np.arctan(3*np.sqrt(2)) + np.arctan(np.sqrt(2))) / 2
    line = np.array([[0., 0.], [np.cos(phi), np.sin(phi)]])
    args = (bicrystal(), 22., I.copy(), line)
    return args, recurrence(*args, 14.)["matches"]


def test_two_to_five_uses_both_real_translations_and_only_mirror_exchange():
    args, rows = _example()
    saved = json.dumps(rows)
    result = symmetry_cells(*args, rows[0])
    json.dumps(result, allow_nan=False)
    a, b = result["candidates"]
    assert "0.000°" in a["label"] and "90.000°" in b["label"]
    first = np.array([rows[0]["v1"], rows[0]["v2"]])
    independent = first[::-1] * [1., -1.]
    assert a["steps"] == ["5 × a₁/2 [−1 1 2]", "2 × a₂/2 [−1 1 6]"]
    for cell, second in [(a, independent), (b, -independent)]:
        assert "exchange" in cell["label"]
        expected = np.stack([np.zeros_like(first), first, first + second, second], axis=1)
        np.testing.assert_allclose(cell["vertices"], expected, atol=1e-13)
        assert cell["atoms"] == [40, 40] and cell["eligible"] and all(cell["paired"])
        assert cell["sources"] == ["CSL", "symmetry", "symmetry", "symmetry"]
        assert cell["distances"][1] == pytest.approx(.04069006096764)
    assert a["distances"][2] == pytest.approx(.0743416833053)
    assert b["distances"][2] == pytest.approx(.0331064702066)
    # Multiples preserve their real lengths, with four times as many sites.
    doubled = symmetry_cells(*args, rows[1])["candidates"]
    assert (rows[1]["m"], rows[1]["n"]) == (4, 10)
    for cell in doubled:
        assert cell["atoms"] == [160, 160]
        np.testing.assert_allclose(np.array(cell["vertices"])[:, 1], 2*first)
    assert json.dumps(rows) == saved
    np.testing.assert_array_equal(args[2], I)


def test_seed_distance_is_distinct_from_minimax_error_and_generated_corners():
    args, (row, _) = _example()
    assert row["error"] < .03
    blocked = symmetry_cells(*args, row, cutoff=.03)["candidates"]
    assert len(blocked) == 2 and not any(c["eligible"] for c in blocked)
    assert all(not c["paired"][1] for c in blocked)
    # A generated corner can be outside the cutoff. It is a true site of
    # each grain, as in manual completion, not a new local-neighbor claim.
    good, other = symmetry_cells(*args, row, cutoff=.05)["candidates"]
    assert good["eligible"] and good["paired"] == [True]*4
    assert other["eligible"] and other["paired"] == [True, True, False, True]
    assert "C3" in other["summary"]


def test_pairing_uses_real_origins_even_if_boundary_start_is_between_atoms():
    (pair, angle, gradients, line), rows = _example()
    ref = rows[0]
    shifted = line + [1.33, -1.9]
    args = (pair, angle, gradients, shifted, ref)
    cell = symmetry_cells(*args)["candidates"][0]
    shifts = np.array([[.25, -.35], [.25, -.35]])
    history = [[], [dict(delta=[.2, 0])]]
    moved = symmetry_cells(*args, translations=shifts, grain_displacements=history)["candidates"][0]
    expected = np.asarray(cell["vertices"]) + (shifts + [[0., 0.], [.2, 0.]])[:, None]
    np.testing.assert_allclose(moved["vertices"], expected)
    assert moved["distances"][0] == pytest.approx(.2) and not moved["eligible"]
    with pytest.raises(ValueError, match="Regional"):
        symmetry_cells(*args, grain_displacements=[[dict(delta=[1., 0.], bounds=[0, 1, 0, 1])], []])
    with pytest.raises(ValueError, match="return"):
        symmetry_cells(*args[:-1], {**ref, "k1": [1, 0]})


def test_actual_symmetry_survives_mirror_fit_and_rotates_with_common_rigid_motion():
    args, (ref, _) = _example()
    pair, angle, gradients, line = args
    original = np.array(symmetry_cells(*args, ref)["candidates"][0]["vertices"])
    fit = next(c.fit for c in cell_completion_candidates(original[:, :2], angle)
               if np.allclose(c.vertices, original))
    fitted = pair, angle, (fit.cell.f1, fit.cell.f2), fit.vertices[0, :2]
    exact, = recurrence(*fitted, 7, 0)["matches"]
    cells = symmetry_cells(*fitted, exact, translations=fit.translations)["candidates"]
    assert len(cells) == 2 and all(c["sources"] == ["CSL"]*4 for c in cells)
    np.testing.assert_allclose(cells[0]["vertices"], fit.vertices, atol=1e-12)
    # The common mirror rotates in space. A shear that breaks it removes
    # both solutions, even though an acceptable first edge still exists.
    for matrix, expected in [(rotation_matrix_2d(17), 2), (np.array([[1., .05], [0., 1.]]), 0)]:
        transformed = pair, angle, matrix @ gradients, line @ matrix.T
        row, = recurrence(*transformed, 7.)["matches"]
        options = symmetry_cells(*transformed, row)["candidates"]
        assert len(options) == expected
        if options:
            np.testing.assert_allclose(options[0]["vertices"], original @ matrix.T, atol=1e-12)


@pytest.mark.parametrize("projected", [False, True])
def test_nearest_neighbor_check_against_infinite_lattice_competitors(projected):
    # Keep a common quarter-turn. A separation below the distance threshold
    # can still lose to a closer atom, including columns in another layer.
    pair = bicrystal(("SC", "FCC") if projected else "FCC", "001")
    args = pair, 0., I, [[0., 0.], [1., 0.]]
    ref = recurrence(*args, 3., 0.)["matches"][0]
    direction = np.array([1., 0.]) if projected else np.array([1., 1.])/np.sqrt(2)
    for dx, passes in [(.19, True), (.45, False)]:
        shifts = np.array([[0., 0.], dx * direction])
        cells = symmetry_cells(*args, ref, translations=shifts, cutoff=.5)["candidates"]
        assert cells and all(c["eligible"] is passes for c in cells)
        assert all(c["paired"][0] is passes for c in cells)


@pytest.mark.parametrize("cutoff", [True, None, 0, np.nan, np.inf, .51])
def test_invalid_distance(cutoff):
    args, rows = _example()
    with pytest.raises(ValueError, match="distance"):
        symmetry_cells(*args, rows[0], cutoff=cutoff)
