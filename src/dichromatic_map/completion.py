"""Same-layer cell completion from paired atoms, independent of the viewer.

Symmetries act on translation vectors, with grain exchange when required.
Generated vertices are certified by integer lattice coordinates, not by a
nearest-neighbor cutoff. No deformation is applied by these functions.
Two different grains (see ``crystal.Bicrystal``) use one picked layer per grain
and only operations shared by both lattices; grain exchange is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product

import numpy as np

from .cells import bases, checked_integer_array, determinant, validate_cell_vertices
from .crystal import bicrystal, get_geometry, grain_layer_pair, rotation_matrix_2d
from .strain import SelectedCellStrain, strain_selected_cell


@dataclass(frozen=True)
class CellCompletion:
    description: str
    source: str
    vertices: np.ndarray  # grain x four perimeter vertices x xy; original atoms
    atoms: tuple[int, int]  # reference atoms per selected layer, per grain
    areas: tuple[float, float]  # original cell areas / a0^2
    fit: SelectedCellStrain | None
    error: str | None


def _integer_vertices(vertices, grain_bases, geometries, layers):
    result, phases = [], []
    for points, basis, geometry, layer in zip(vertices, grain_bases, geometries, layers):
        offset = geometry.layer_offsets_half_indices[layer] @ geometry.frame[:, :2] / 2
        phase = np.linalg.solve(geometry.planar_basis, offset)
        coordinates = np.linalg.solve(basis, points.T).T - phase
        integers = np.rint(coordinates)
        if np.max(np.linalg.norm((coordinates - integers) @ basis.T, axis=1)) > 1e-7:
            raise ValueError("Vertices must be original atoms in the same selected layer")
        result.append(checked_integer_array(integers))
        phases.append(phase)
    return np.array(result), np.array(phases)


@lru_cache(maxsize=128)
def _plane_operations(lattice, axis):
    """Restrictions of cubic point operations preserving the axial line."""
    geometry = get_geometry(lattice, axis)
    direction = geometry.axis_indices
    plane = geometry.frame[:, :2]
    operations = []
    for permutation in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            cubic = np.eye(3, dtype=int)[list(permutation)] * np.array(signs)[:, None]
            transformed = cubic @ direction
            if not (np.array_equal(transformed, direction)
                    or np.array_equal(transformed, -direction)):
                continue
            operation = plane.T @ cubic @ plane
            if not any(np.allclose(operation, old, atol=1e-10, rtol=0) for old in operations):
                operation.setflags(write=False)
                operations.append(operation)
    return tuple(operations)


def _operation_label(operation, exchange):
    degrees = np.degrees(np.arctan2(operation[1, 0], operation[0, 0]))
    if np.linalg.det(operation) < 0:
        description = f"Mirror at {round(float(degrees) / 2, 3) % 180:.3f}°"
    else:
        description = f"Rotation {degrees:+.3f}°"
    return description + (" · exchange G1/G2" if exchange else "")


def _symmetry_steps(angle, crystal, grain_bases, edge, deformations=None):
    """Transform an integer edge using BOTH same-layer translation lattices.

    A symmetry shared by two different lattices is one of grain 1's own
    operations, so those candidates suffice; exchange needs identical grains.
    The bases and integer coefficients refer to the original crystal. Under
    deformation the operation has to survive as a single spatial isometry.
    """
    rotations = [rotation_matrix_2d(sign * angle / 2) for sign in (1, -1)]
    groups = [_plane_operations(lattice, axis) for lattice, axis in zip(crystal.lattices, crystal.axes)]
    exact_edge = np.asarray(edge, dtype=object)
    if deformations is not None:
        inverse = np.linalg.inv(deformations)
    for exchange in (False, True) if crystal.homophase else (False,):
        source = (1, 0) if exchange else (0, 1)
        for local in groups[0]:
            operation = rotations[0] @ local @ rotations[source[0]].T
            # A single plane can have an accidental mirror that the rest
            # of the crystal lacks. Check the cubic little group of G2 too.
            counterpart = rotations[1].T @ operation @ rotations[source[1]]
            if not np.any(np.max(np.abs(groups[1] - counterpart), axis=(1, 2)) < 1e-9):
                continue
            steps = []
            for target, origin in enumerate(source):
                mapping = np.linalg.solve(grain_bases[target], operation @ grain_bases[origin])
                integer = checked_integer_array(np.rint(mapping))
                if (not np.allclose(mapping, integer, atol=1e-9, rtol=0)
                        or abs(determinant(integer)) != 1):
                    break
                steps.append(integer @ exact_edge[origin])
            else:
                if deformations is not None:
                    # Q F_source = F_target Q0 must hold for the SAME Q in both grains.
                    first, second = (deformations[g] @ operation @ inverse[s]
                                     for g, s in enumerate(source))
                    if (not np.allclose(first, second, atol=1e-9, rtol=0)
                            or not np.allclose(first.T @ first, np.eye(2), atol=1e-9, rtol=0)):
                        continue
                    operation = first
                yield checked_integer_array(steps), _operation_label(operation, exchange)


def cell_completion_candidates(
    vertices, angle, *, lattice="FCC", axis="110", layer=0,
    percent=2.0, max_rotation_deg=1.0, scale=1.0,
):
    """Complete two paired vertices by symmetry, or three by parallelogram closure.

    Inputs are unstrained analysis coordinates in perimeter order. Every
    candidate preserves the picked endpoints and contains certified same-layer
    atoms. Fit failures remain visible as candidates with an explanatory error.
    These bounded cubic symmetry candidates need not be primitive or exhaustive.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape not in ((2, 2, 2), (2, 3, 2)) or not np.all(np.isfinite(vertices)):
        raise ValueError("Select two or three finite paired vertices first")
    crystal = bicrystal(lattice, axis, scale)
    maximum = 180 if crystal.homophase else 360
    if not np.isfinite(angle) or not 0 <= angle <= maximum:
        raise ValueError(f"Reference angle must be in [0,{maximum}] degrees")
    if not np.isfinite(percent) or not 0 < percent <= 10:
        raise ValueError("Strain limit must be in (0,10]%")
    if not np.isfinite(max_rotation_deg) or not 0 <= max_rotation_deg <= 5:
        raise ValueError("Rotation limit must be in [0,5] degrees per grain")
    try:
        layers = grain_layer_pair(layer, crystal)
    except ValueError:
        raise ValueError("Select one valid axial layer") from None
    grain_bases = bases(angle, crystal)
    indices, phases = _integer_vertices(vertices, grain_bases, crystal.geometries, layers)
    count = vertices.shape[1]
    proposed = []
    if count == 3:
        exact_indices = indices.astype(object)
        fourth = checked_integer_array(exact_indices[:, 0] + exact_indices[:, 2] - exact_indices[:, 1])
        integer_cells = np.concatenate((indices, fourth[:, None]), axis=1)
        proposed.append(("Parallelogram closure", "closure", integer_cells))
    else:
        edge = indices[:, 1].astype(object) - indices[:, 0].astype(object)
        for steps, description in _symmetry_steps(angle, crystal, grain_bases, edge):
            exact_indices, exact_steps = indices.astype(object), steps.astype(object)
            integer_cells = checked_integer_array(np.stack(
                (exact_indices[:, 0], exact_indices[:, 1], exact_indices[:, 1] + exact_steps,
                 exact_indices[:, 0] + exact_steps), axis=1,
            ))
            proposed.append((description, "symmetry", integer_cells))

    results, seen = [], set()
    for description, source, integer_cells in proposed:
        key = tuple(integer_cells.ravel())
        if key in seen:
            continue
        seen.add(key)
        exact_cells = integer_cells.astype(object)
        matrices = checked_integer_array(
            exact_cells[:, [1, 3]] - exact_cells[:, :1]
        ).transpose(0, 2, 1)
        determinants = [determinant(matrix) for matrix in matrices]
        if determinants[0] * determinants[1] <= 0:
            continue
        polygons = np.array([
            (integer + phase) @ basis.T
            for integer, phase, basis in zip(integer_cells, phases, grain_bases)
        ])
        polygons[:, :count] = vertices  # preserve every originally selected atom
        try:
            for polygon in (*polygons, polygons.mean(axis=0)):
                validate_cell_vertices(polygon)
        except ValueError:
            continue
        areas = tuple(float(abs(np.linalg.det(basis @ matrix)))
                      for basis, matrix in zip(grain_bases, matrices))
        try:
            fit = strain_selected_cell(
                polygons, angle, percent, crystal.lattice, crystal.axis, layers,
                max_rotation_deg=max_rotation_deg, scale=crystal.scale,
            )
            error = None
        except ValueError as exc:
            fit, error = None, str(exc)
        results.append(CellCompletion(
            description, source, polygons, tuple(abs(d) for d in determinants), areas, fit, error,
        ))
    return sorted(results, key=lambda candidate: (
        candidate.fit is None, sum(candidate.atoms),
        candidate.fit.cell.max_strain if candidate.fit is not None else float("inf"),
        candidate.description,
    ))
