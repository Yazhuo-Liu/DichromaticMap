"""Selected-cell strain fitting and tensor readouts, independent of Qt."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .affine import affine_points
from .crystal import bicrystal, grain_layer_pair, rotation_matrix_2d
from .cells import (
    StrainedCell, bases, checked_integer_array, determinant, validate_cell_vertices,
)

DEFAULT_STRAIN_PERCENT = 2.0


@dataclass(frozen=True)
class SelectedCellStrain:
    """Exact homogeneous alignment of four selected same-layer atom pairs."""

    cell: StrainedCell
    translations: np.ndarray  # two uniform shifts, x' = Fg x + tg
    vertices: np.ndarray  # (2,4,2), actual transformed endpoints
    origin: np.ndarray  # common C1, not necessarily the laboratory origin
    residual: float  # maximum selected-pair separation / a0
    rotations_deg: np.ndarray  # polar rigid rotation, separate from strain
    stretches: np.ndarray  # singular values, not eigenvalues of a nonsymmetric F


@dataclass(frozen=True)
class CanonicalCellBasis:
    """A shared integer change of basis; grain labels and deformations are fixed."""

    m1: np.ndarray
    m2: np.ndarray
    cell: np.ndarray
    transform: np.ndarray


def canonical_cell_basis(cell, angle):
    """Canonical column-Hermite basis of the SAME common translation lattice.

    G1 fixes the convention: m1 = [[a,b],[0,c]], a,c > 0, 0 <= b < a.
    The same exact integer unimodular transform is applied to m2. Python
    integers prevent overflow in extended Euclid and column operations.
    Common vectors are rebuilt from the unchanged G1 F and reference basis,
    not from a floating sequence of swaps/subtractions. This normalizes basis
    choice only; it does not fold crystal symmetries, exchange grains, round
    angles/F, or promise identical floating outputs across NumPy platforms.
    """
    if not np.isfinite(angle):
        raise ValueError("Canonical cell requires a finite reference angle")
    matrices = []
    for matrix in (cell.m1, cell.m2):
        array = np.asarray(matrix)
        if (array.shape != (2, 2) or array.dtype.kind not in "iufO"
                or any(isinstance(value, (bool, np.bool_)) for value in array.flat)):
            raise ValueError("Canonical cell requires integer 2-by-2 edge matrices")
        values = []
        for value in array.flat:
            if isinstance(value, (int, np.integer)):
                values.append(int(value))
            elif (isinstance(value, (float, np.floating)) and np.isfinite(value)
                  and value == np.floor(value)):
                values.append(int(value))
            else:
                raise ValueError("Canonical cell requires finite integer edge matrices")
        matrices.append(np.array(values, dtype=object).reshape(2, 2))
    m1, m2 = matrices
    det1, det2 = determinant(m1), determinant(m2)
    if det1 * det2 <= 0:
        raise ValueError("Canonical cell requires compatible nonzero edge determinants")
    f = np.asarray((cell.f1, cell.f2), dtype=float)
    common = np.asarray(cell.cell, dtype=float)
    if (f.shape != (2, 2, 2) or common.shape != (2, 2)
            or not np.all(np.isfinite(f)) or not np.all(np.isfinite(common))):
        raise ValueError("Canonical cell requires finite deformations and common vectors")
    grain_bases = bases(angle, cell.lattice, cell.axis, cell.scale)
    for deformation, basis, matrix in zip(f, grain_bases, matrices):
        if not np.allclose(deformation @ basis @ np.asarray(matrix, dtype=float),
                           common, atol=1e-8, rtol=1e-9):
            raise ValueError("Canonical cell has inconsistent common translations")

    # Extended Euclid: c*u + d*v = gcd(c,d), with a positive gcd.
    c, d = m1[1]
    old_r, r, old_u, u, old_v, v = abs(c), abs(d), 1, 0, 0, 1
    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_u, u = u, old_u - quotient * u
        old_v, v = v, old_v - quotient * v
    divisor = old_r
    second = np.array([old_u * (1 if c >= 0 else -1),
                       old_v * (1 if d >= 0 else -1)], dtype=object)
    first = np.array([d // divisor, -c // divisor], dtype=object)
    if det1 < 0:
        first = -first
    width = abs(det1) // divisor
    second -= ((m1[0] @ second) // width) * first
    transform = np.column_stack((first, second))
    canonical_m1, canonical_m2 = m1 @ transform, m2 @ transform
    canonical_common = (f[0] @ grain_bases[0]) @ np.asarray(canonical_m1, dtype=float)
    if not np.all(np.isfinite(canonical_common)):
        raise ValueError("Canonical cell vectors exceed the numerical range")
    return CanonicalCellBasis(canonical_m1, canonical_m2, canonical_common, transform)


def _selected_deformations(solution, pure_strain):
    f = np.tile(np.eye(2), (2, 1, 1))
    if pure_strain:
        for g in (0, 1):
            f[g, 0, 0] += solution[3 * g]
            f[g, 1, 1] += solution[3 * g + 1]
            f[g, 0, 1] = f[g, 1, 0] = solution[3 * g + 2] / np.sqrt(2)
    else:
        f += solution.reshape(2, 2, 2)
    return f


def _selected_components(f, pure_strain):
    increments = f - np.eye(2)
    if pure_strain:
        return np.column_stack((increments[:, 0, 0], increments[:, 1, 1],
                                np.sqrt(2) * increments[:, 0, 1])).ravel()
    return increments.ravel()


def _project_selected_bounds(f, strain_limit, rotation_limit):
    """Nearest bounded 2D polar deformation, with no grain exchange.

    For fixed R, the closest admissible U is the spectral clipping of
    sym(R.T F). In 2D its eigenvalue gap is independent of the rotation;
    its trace is largest at F's proper polar angle. Thus the closest allowed
    angle is that polar angle clipped to the permitted interval. This also
    handles singular/reflected intermediate iterates without accepting them.
    """
    projected = np.empty_like(f)
    for grain, matrix in enumerate(f):
        polar_angle = np.arctan2(matrix[1, 0] - matrix[0, 1], np.trace(matrix))
        angle = np.clip(polar_angle, -rotation_limit, rotation_limit)
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array(((cosine, -sine), (sine, cosine)))
        stretch = rotation.T @ matrix
        stretch = (stretch + stretch.T) / 2
        values, vectors = np.linalg.eigh(stretch)
        values = np.clip(values, 1 - strain_limit, 1 + strain_limit)
        projected[grain] = rotation @ ((vectors * values) @ vectors.T)
    return projected


def _bounded_selected_solution(constraints, rhs, solution, strain_limit,
                               max_rotation_deg, pure_strain):
    """Try an equality-preserving bounded fit only after the default exceeds limits.

    Dykstra projections solve the convex pure-strain feasibility problem.
    Allowing rotations makes the stretch lower bound nonconvex; the same
    bounded iteration is a feasibility attempt, not an infeasibility proof or
    elastic optimum. Every returned fit is checked independently below.
    The pseudoinverse uses the original least-squares rank cutoff.
    """
    if np.max(np.abs(constraints @ solution - rhs)) > 1e-8:
        return None  # Incompatible fourth vertices cannot be fixed by bounds.
    inverse = np.linalg.pinv(constraints, rcond=1e-11)
    affine_correction = np.zeros_like(solution)
    bounds_correction = np.zeros_like(solution)
    rotation_limit = np.radians(max_rotation_deg)
    current = solution.copy()
    unchanged = 0
    for _ in range(4096):
        trial = current + bounds_correction
        bounded = _selected_components(_project_selected_bounds(
            _selected_deformations(trial, pure_strain), strain_limit, rotation_limit
        ), pure_strain)
        bounds_correction = trial - bounded
        trial = bounded + affine_correction
        aligned = trial + inverse @ (rhs - constraints @ trial)
        affine_correction = trial - aligned
        f = _selected_deformations(aligned, pure_strain)
        left, stretches, right = np.linalg.svd(f)
        rotation = left @ right
        angles = np.degrees(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
        if (np.all(np.linalg.det(f) > 0)
                and np.max(np.abs(stretches - 1)) <= strain_limit + 1e-12
                and np.max(np.abs(angles)) <= max_rotation_deg + 1e-9
                and np.max(np.abs(constraints @ aligned - rhs)) <= 1e-9):
            return aligned
        # Disjoint sets can leave the primal iterate stationary while dual
        # corrections grow. Bound both runtime and numerical accumulation.
        if np.max(np.abs(aligned - current)) <= 128 * np.finfo(float).eps:
            unchanged += 1
            if unchanged == 32:
                return None
        else:
            unchanged = 0
        if not np.all(np.isfinite(aligned)):
            return None
        current = aligned
    return None


def strain_selected_cell(
    vertices,
    angle,
    percent=DEFAULT_STRAIN_PERCENT,
    lattice="FCC",
    axis="110",
    layer=0,
    max_rotation_deg=1.0,
    *,
    scale=1.0,
):
    """Align all four pairs by bounded, homogeneous in-plane deformation.

    First minimize sum_g ||Fg-I||_F^2 under equality of centered vertex sets.
    If that solution exceeds the bounds, attempt a bounded feasible fit.
    Small rotations are allowed and bounded separately using Fg = Rg Ug.
    A zero rotation limit selects the symmetric, pure-strain solve instead.
    No individual atoms are snapped.
    The two centroids are placed at their original midpoint by uniform shifts.
    Integer same-layer edge vectors certify common translations; all FOUR pairs
    are validated independently, so an incompatible fourth corner is not ignored.
    Two different grains (per-grain ``lattice``/``axis`` or ``scale``) take one
    layer per grain, since their axial layers are unrelated; reference angles
    then span [0,360].
    This is geometric compatibility, not an elastic-energy minimum.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape != (2, 4, 2):
        raise ValueError("Select four paired atom vertices first")
    for polygon in vertices:
        validate_cell_vertices(polygon)
    if not np.isfinite(percent) or not 0 < percent <= 10:
        raise ValueError("Strain limit must be in (0,10]%")
    crystal = bicrystal(lattice, axis, scale)
    if crystal.homophase:
        if not np.isfinite(angle) or not 0 <= angle <= 180:
            raise ValueError("Reference angle must be in [0,180] degrees")
    elif not np.isfinite(angle) or not 0 <= angle <= 360:
        raise ValueError("Reference angle must be in [0,360] degrees")
    if not np.isfinite(max_rotation_deg) or not 0 <= max_rotation_deg <= 5:
        raise ValueError("Rotation limit must be in [0,5] degrees per grain")
    try:
        layers = grain_layer_pair(layer, crystal)
    except ValueError:
        raise ValueError("Select one valid axial layer") from None
    grain_bases = bases(angle, crystal)
    matrices = []
    for polygon, basis, geometry, grain_layer in zip(
        vertices, grain_bases, crystal.geometries, layers
    ):
        reference_offset = (
            geometry.layer_offsets_half_indices[grain_layer] @ geometry.frame[:, :2] / 2
        )
        phase = np.linalg.solve(geometry.planar_basis, reference_offset)
        indices = polygon @ np.linalg.inv(basis).T - phase
        integer = checked_integer_array(np.rint(indices))
        if np.max(np.linalg.norm((indices - integer) @ basis.T, axis=1)) > 1e-7:
            raise ValueError(
                "Vertices must be original atoms in the same selected layer"
            )
        matrices.append(checked_integer_array(
            integer[[1, 3]].astype(object) - integer[0].astype(object)
        ).T)
    if determinant(matrices[0]) * determinant(matrices[1]) <= 0:
        raise ValueError("The selected cells have incompatible orientation")

    centroids = vertices.mean(axis=1)
    a, b = vertices - centroids[:, None, :]
    pure_strain = max_rotation_deg == 0
    constraints = np.zeros((8, 6 if pure_strain else 8))
    root2 = np.sqrt(2)
    for i in range(4):
        x, y = a[i]
        u, v = b[i]
        if pure_strain:
            constraints[2 * i] = (x, 0, y / root2, -u, 0, -v / root2)
            constraints[2 * i + 1] = (0, y, x / root2, 0, -v, -u / root2)
        else:
            constraints[2 * i] = (x, y, 0, 0, -u, -v, 0, 0)
            constraints[2 * i + 1] = (0, 0, x, y, 0, 0, -u, -v)
    rhs = (b - a).ravel()
    solution = np.linalg.lstsq(constraints, rhs, rcond=1e-11)[0]
    f = _selected_deformations(solution, pure_strain)
    left, stretches, right = np.linalg.svd(f)
    rotation = left @ right
    rotations_deg = np.degrees(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
    if np.min(stretches) <= 1e-10 or np.any(np.linalg.det(f) <= 0):
        raise ValueError(
            "All four pairs cannot be aligned without collapse/reflection; choose another cell"
        )
    max_strain = float(np.max(np.abs(stretches - 1)))
    if (max_strain > percent / 100 + 1e-12
            or np.max(np.abs(rotations_deg)) > max_rotation_deg + 1e-9):
        # Any bounded F maps each edge length into [(1-e)L, (1+e)L].
        # This necessary certificate cheaply rules out many impossible fits
        # before the iterative fallback, independently of allowed rotations.
        edge_lengths = np.linalg.norm(
            vertices[:, :, None, :] - vertices[:, None, :, :], axis=-1
        )
        length_difference = np.abs(edge_lengths[0] - edge_lengths[1])
        feasible_lengths = np.all(length_difference <=
            (percent / 100 + 1e-12) * edge_lengths.sum(axis=0) + 1e-10)
        # F2 = F1 T. For two positive stretches bounded by 1 +/- e,
        # the polar rotation of their product differs from the intervening
        # rotation by at most asin(e**2): in 2D each stretch's anisotropy
        # (lambda_max-lambda_min)/(lambda_max+lambda_min) is at most e.
        # Hence this is a necessary rotation certificate, not a heuristic.
        original_edges = [basis @ matrix for basis, matrix in zip(grain_bases, matrices)]
        relative = np.linalg.solve(original_edges[1].T, original_edges[0].T).T
        relative_angle = abs(np.degrees(np.arctan2(
            relative[1, 0] - relative[0, 1], np.trace(relative)
        )))
        angle_slack = (1e-8 + 256 * np.finfo(float).eps
                       * np.linalg.cond(original_edges[1]) * 180 / np.pi)
        feasible_rotation = relative_angle <= (2 * max_rotation_deg
            + np.degrees(np.arcsin((percent / 100 + 1e-12)**2)) + angle_slack)
        bounded = (_bounded_selected_solution(
            constraints, rhs, solution, percent / 100, max_rotation_deg, pure_strain
        ) if feasible_lengths and feasible_rotation else None)
        if bounded is not None:
            f = _selected_deformations(bounded, pure_strain)
            left, stretches, right = np.linalg.svd(f)
            rotation = left @ right
            rotations_deg = np.degrees(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
            max_strain = float(np.max(np.abs(stretches - 1)))
    if max_strain > percent / 100 + 1e-12:
        raise ValueError(
            f"No bounded fit found; least-change fit uses {100*max_strain:.6f}% principal strain, above the {percent:.4f}% limit. Nothing was changed."
        )
    if np.max(np.abs(rotations_deg)) > max_rotation_deg + 1e-9:
        raise ValueError(
            f"No bounded fit found; least-change fit uses {np.max(np.abs(rotations_deg)):.6f}° rotation, above the {max_rotation_deg:.4f}° per-grain limit. Nothing was changed."
        )
    target_centroid = centroids.mean(axis=0)
    shifts = np.array([affine_points(centroid, -deformation, target_centroid)
                       for centroid, deformation in zip(centroids, f)])
    transformed = np.array([affine_points(polygon, deformation, shift)
                            for polygon, deformation, shift in zip(vertices, f, shifts)])
    residual = float(np.max(np.linalg.norm(transformed[0] - transformed[1], axis=1)))
    common = f[0] @ grain_bases[0] @ matrices[0]
    periodic_error = np.max(np.abs(common - f[1] @ grain_bases[1] @ matrices[1]))
    if residual > 1e-8 or periodic_error > 1e-8:
        raise ValueError(
            "No exact homogeneous alignment of all four pairs; choose another cell"
        )
    cell = StrainedCell(
        *matrices, f[0], f[1], common, max_strain, crystal.lattice, crystal.axis, crystal.scale
    )
    return SelectedCellStrain(
        cell,
        shifts,
        transformed,
        transformed[:, 0].mean(axis=0),
        residual,
        rotations_deg,
        stretches,
    )


def strain_tensors(cell, angle):
    """Return dimensionless 3D Green-Lagrange E in each reference cubic frame."""
    crystal = bicrystal(cell.lattice, cell.axis, getattr(cell, "scale", 1.0))
    tensors = []
    for g, (f, geometry) in enumerate(zip((cell.f1, cell.f2), crystal.geometries)):
        projection = geometry.frame
        t = np.deg2rad((1 if g == 0 else -1) * angle / 2)
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        f3 = np.eye(3)
        f3[:2, :2] = r.T @ f @ r
        tensors.append(projection @ ((f3.T @ f3 - np.eye(3)) / 2) @ projection.T)
    return tuple(tensors)


def selected_cell_strain_readout(
    fit: SelectedCellStrain,
    angle: float,
    *,
    strain_limit_percent: float,
    rotation_limit_deg: float,
) -> str:
    """Describe an applied fit without changing it or depending on the view.

    F, R, U and the 2D E tensor use unrotated analysis coordinates. The 3D E
    tensor uses each original grain's cubic frame. Principal strains are
    engineering stretches minus one, not the eigenvalues of E.
    """
    cell = fit.cell
    crystal = cell.crystal

    def array(values):
        return np.array2string(
            np.asarray(values, dtype=float),
            formatter={"float_kind": lambda value: f"{value:+.8f}"},
            max_line_width=100,
        )

    lines = [
        "SELECTED-CELL STRAIN DETAILS",
        _crystal_line(crystal),
        f"Reference θ = {angle:.8f}°",
        f"Polar-frame θ = {angle + fit.rotations_deg[0] - fit.rotations_deg[1]:.8f}°",
        f"Max |principal strain| = {100 * cell.max_strain:.8f}%",
    ]
    # Put both grains' main results first, before the longer tensor report.
    for grain in (0, 1):
        lines.extend(
            [
                f"G{grain + 1} rotation = {fit.rotations_deg[grain]:+.8f}°",
                "principal strains (%):",
                array(100 * (fit.stretches[grain] - 1)),
            ]
        )
    lines.extend(
        [
            "",
            "Limits used for this fit",
            f"Strain limit = {strain_limit_percent:.6f}%",
            f"Rotation limit / grain = {rotation_limit_deg:.6f}°",
        ]
    )
    for grain, (f, e_cubic) in enumerate(
        zip((cell.f1, cell.f2), strain_tensors(cell, angle))
    ):
        rotation = rotation_matrix_2d(fit.rotations_deg[grain])
        stretch = rotation.T @ f
        e_analysis = (f.T @ f - np.eye(2)) / 2
        lines.extend(
            [
                "",
                f"G{grain + 1}",
                f"Polar rotation = {fit.rotations_deg[grain]:+.8f}°",
                "Principal stretch factors:",
                array(fit.stretches[grain]),
                "principal strains (%):",
                array(100 * (fit.stretches[grain] - 1)),
                f"Area ratio det(F) = {np.linalg.det(f):.10f}",
                f"Area change = {100 * (np.linalg.det(f) - 1):+.8f}%",
                "Uniform shift t / a₀ (analysis x,y):",
                array(fit.translations[grain]),
                "F (analysis x,y; dimensionless):",
                array(f),
                "R (analysis x,y; dimensionless):",
                array(rotation),
                "U (analysis x,y; dimensionless):",
                array(stretch),
                "E = (FᵀF - I)/2 (analysis x,y; dimensionless):",
                array(e_analysis),
                "E (reference grain cubic [100],[010],[001]; dimensionless):",
                array(e_cubic),
            ]
        )
    residuals = np.linalg.norm(fit.vertices[0] - fit.vertices[1], axis=1)
    lines.extend(
        [
            "",
            "Four-pair alignment",
            f"Maximum residual = {fit.residual:.6e} a₀",
            *[
                f"C{index + 1} pair residual = {value:.6e} a₀"
                for index, value in enumerate(residuals)
            ],
            "Common C1 origin / a₀ (analysis x,y):",
            array(fit.origin),
            "Common translation vectors a,b as columns / a₀ (analysis x,y):",
            array(cell.cell),
            f"Common in-plane area = {abs(np.linalg.det(cell.cell)):.8f} a₀²",
            "Common translations verified; the cell may be nonprimitive.",
            ("Full-lattice exact CSL is recomputed separately, layer by layer."
             if crystal.homophase else
             "Full-lattice coincident columns are recomputed separately, across layers."),
            "",
            "Coordinate convention",
            "x' = F x + t; x is the original atom position in analysis x,y.",
            "F = R U: rigid rotation R and symmetric stretch U.",
            "Positive rotation is counterclockwise in analysis x,y.",
            "Display rotation is excluded; axial stretch = 1 (axial strain = 0).",
            "principal strains = stretch - 1; positive = tension, negative = compression.",
            "One uniform transform per grain, applied to ALL axial layers.",
            "Not stress-free; no atomic relaxation or energy minimization.",
        ]
    )
    return "\n".join(lines)


def _crystal_line(crystal):
    """Name both grains; a lattice-constant ratio is stated when it differs."""
    if crystal.homophase:
        geometry = crystal.geometries[0]
        return f"{geometry.lattice}; tilt axis {geometry.axis_label}"
    grains = "; ".join(
        f"G{grain + 1} {geometry.lattice} {geometry.axis_label}"
        for grain, geometry in enumerate(crystal.geometries)
    )
    return f"{grains}; a0(G2)/a0(G1) = {crystal.scale:.8g}"


def _axial_vector(half_indices, unit="a0"):
    coefficient = f"{unit}/2"
    if np.all(half_indices % 2 == 0):
        half_indices = half_indices // 2
        coefficient = unit
    return f"({coefficient})[{' '.join(str(int(x)) for x in half_indices)}]"


def tensor_readout(cell, angle, selected=False):
    """3D strain and common translations, with units and frame explicit."""
    crystal = cell.crystal
    geometry = crystal.geometries[0]
    fit = "selected-cell F1/F2" if selected else "applied F1/F2"
    lines = [("Full axial repeat (all layers): " if selected else "") + cell.label()]
    if crystal.homophase:
        lines.append(f"{geometry.lattice}; {fit}; {geometry.axis_label} axial strain = 0")
    else:
        lines.extend((_crystal_line(crystal), f"{fit}; axial strain = 0 in both grains"))
    lines.append("Green-Lagrange E (grain cubic [100],[010],[001] frame):")
    for g, e3 in enumerate(strain_tensors(cell, angle)):
        lines.append(
            f"G{g+1}:\n" + np.array2string(e3, precision=6, suppress_small=True)
        )
    lines.append(
        "Common C1,C2 columns / a0 (unrotated analysis x,y):\n"
        + np.array2string(cell.cell, precision=6)
    )
    if crystal.homophase:
        lines.append(
            f"Common C3 = {_axial_vector(geometry.axial_repeat_half_indices)}; "
            "M1/M2 in A-layer basis:"
        )
    else:
        lines.append(
            "Axial repeats G1 "
            + _axial_vector(crystal.geometries[0].axial_repeat_half_indices, "a0(G1)")
            + ", G2 " + _axial_vector(crystal.geometries[1].axial_repeat_half_indices, "a0(G2)")
            + "; no common C3 is assumed. M1/M2 in each grain's A-layer basis:"
        )
    lines.extend(np.array2string(m) for m in (cell.m1, cell.m2))
    lines.append(
        "Cell may be nonprimitive; counts are not Sigma. "
        + (
            "Selected-vertex least-change fit; no energy fit."
            if selected
            else "Applied cell; no energy fit."
        )
    )
    return "\n".join(lines)
