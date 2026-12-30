"""Small deterministic numerical examples shared by core tests."""

import numpy as np
from dichromatic_map import cells, crystal, matching, strain


def rotation(angle):
    theta = np.deg2rad(angle)
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def fit_integer_cell(angle, m1, m2, **crystal_parameters):
    """Fit explicitly selected A-layer translations with no extra rotation."""
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    first, second = cells.bases(angle, **crystal_parameters)
    vertices = np.stack((uv @ (first @ m1).T, uv @ (second @ m2).T))
    return strain.strain_selected_cell(
        vertices, angle, max_rotation_deg=0, **crystal_parameters
    ).cell


def fcc395_cell():
    """A sheared FCC [110] example with 90 A-layer atoms per grain."""
    return fit_integer_cell(39.5, [[11, -8], [3, 6]], [[6, -12], [7, 1]])


def corners(cell):
    return np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) @ cell.cell.T


def fcc22_diamond_pairs():
    """Four paired FCC [110] B-layer atoms around a 22-degree cell."""
    first = crystal.projected_columns(25, 20, 11, lattice="FCC", axis="110")
    second = crystal.projected_columns(25, 20, -11, lattice="FCC", axis="110")
    pairs = matching.local_near_pairs(first, second, 0.05)
    ids = np.flatnonzero(pairs.layers == 1)
    picked = [
        ids[np.argmin(np.linalg.norm(pairs.midpoints[ids] - target, axis=1))]
        for target in ([0, 5.6], [-2.5, 0], [0, -5.6], [2.5, 0])
    ]
    return pairs.midpoints[picked], np.stack((pairs.first[picked], pairs.second[picked]))
