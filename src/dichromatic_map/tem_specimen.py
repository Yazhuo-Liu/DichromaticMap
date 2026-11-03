"""Finite-thickness projected specimens for the NumPy TEM preview.

The viewer's two overlaid lattices are a construction aid, not a physical
specimen. Select one whole grain or partition the two grains at an explicit
boundary. Every axial phase participates regardless of marker visibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np

from .crystal import (
    GeometryLimitError, bicrystal, misorientation_range, projected_columns,
    rotation_matrix_2d,
)
from .displacements import normalize_grain_displacements


MAX_TEM_COLUMNS = 200_000
MAX_TEM_ATOMS = 20_000_000
MAX_TEM_THICKNESS_ANGSTROM = 1_000.0

# Chemical symbols are data, not an implicit chemical assignment to FCC/BCC.
ELEMENT_SYMBOLS = tuple((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og"
).split())
_ATOMIC_NUMBERS = {symbol: index + 1 for index, symbol in enumerate(ELEMENT_SYMBOLS)}


def atomic_number(symbol):
    """Return Z for an explicitly named chemical element; never infer species."""
    if not isinstance(symbol, str) or symbol not in _ATOMIC_NUMBERS:
        raise ValueError("Choose a valid chemical element symbol, for example Ni or Fe")
    return _ATOMIC_NUMBERS[symbol]


@dataclass(frozen=True)
class ProjectedSpecimen:
    """Weighted atom columns in Angstrom, with origin at the box's lower left.

    Rows need not have unique xy: distinct axial phases or manually shifted
    atoms can project to the same position, and their contributions must add.
    ``weights`` counts real sites along z in the half-open interval [0, t).
    No three-dimensional atom array is allocated.
    """

    positions_angstrom: np.ndarray
    weights: np.ndarray
    atomic_numbers: np.ndarray
    grain_ids: np.ndarray
    layers: np.ndarray
    size_angstrom: tuple[float, float]
    metadata: dict


def _number(value, name, *, positive=False, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    if maximum is not None and value > maximum:
        raise GeometryLimitError(f"{name} must not exceed {maximum:g}")
    return value


def _array(value, shape, name):
    try:
        raw = np.asarray(value)
        if (raw.shape != shape or raw.dtype.kind not in "iuf"
                or any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat)):
            raise ValueError
        result = raw.astype(np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must have finite numeric shape {shape}") from error
    return result


def _phase_weights(geometry, scale_angstrom, thickness):
    """Count layer + n * layer_count below the finite-thickness top surface.

    Integer layer numbers avoid projecting very large reference half-indices
    onto z, where cancellation could change an atom's axial phase.
    """
    spacing = geometry.layer_spacing * scale_angstrom
    period = geometry.axial_period * scale_angstrom
    if not np.isfinite(period) or period <= 0 or not np.isfinite(spacing) or spacing <= 0:
        raise GeometryLimitError("The lattice constant cannot resolve an axial repeat")
    result = []
    for layer in range(geometry.layer_count):
        phase = layer * spacing
        if phase >= thickness:
            result.append(0)
            continue
        repeats = (thickness - phase) / period
        if not np.isfinite(repeats) or repeats > MAX_TEM_ATOMS:
            raise GeometryLimitError("TEM thickness requires too many atoms along one column")
        count = max(0, ceil(repeats))
        # Correct a quotient that rounded across an integer. Compare the
        # actual representable site to the half-open top surface instead of
        # adding an arbitrary epsilon that includes an extra atomic plane.
        while count and phase + (count - 1) * period >= thickness:
            count -= 1
        while phase + count * period < thickness:
            count += 1
        result.append(count)
    return np.asarray(result, dtype=np.int64)


def build_projected_specimen(
    *, crystal, lattice_constant, angle_deg, width, height, thickness_angstrom,
    center=(0.0, 0.0), display_rotation_deg=0.0, deformations=None,
    translations=None, grain_displacements=None, elements=("Ni", "Ni"),
    source="grain1", boundary=None, arrangement=1,
):
    """Build a finite-thickness projected specimen from physical model inputs.

    ``width``, ``height`` and ``center`` describe the displayed view in G1 a0
    units. Output xy follows that view's rotation and starts at its lower-left
    corner. Physical deformation, manual shifts and the GB are evaluated in
    unrotated model coordinates first. A caller may enlarge this same view to
    pad its image calculation, then crop back to the requested field of view.

    ``source`` is ``grain1``, ``grain2`` or ``boundary``. The latter requires
    two GB points: arrangement 1 assigns G1 to the left and G2 to the right;
    arrangement 2 reverses them. Sites exactly on the dividing line belong to
    G1 only. No layer visibility mask is accepted: hidden display layers are
    still part of the material. Axial phases start at each grain's z=0 origin.
    """
    crystal = bicrystal(crystal)
    a0 = _number(lattice_constant, "Lattice constant / Angstrom", positive=True)
    width = _number(width, "TEM field width / a0", positive=True)
    height = _number(height, "TEM field height / a0", positive=True)
    thickness = _number(thickness_angstrom, "TEM thickness / Angstrom", positive=True,
                        maximum=MAX_TEM_THICKNESS_ANGSTROM)
    angle = _number(angle_deg, "Misorientation angle")
    angle_range = misorientation_range(crystal.axis, crystal.lattice, scale=crystal.scale)
    if not 0 <= angle <= angle_range.maximum_deg:
        raise ValueError("Misorientation angle is outside this bicrystal's allowed range")
    rotation = rotation_matrix_2d(_number(display_rotation_deg, "Display rotation"))
    center = _array(center, (2,), "TEM view center")
    matrices = _array(np.tile(np.eye(2), (2, 1, 1)) if deformations is None else deformations,
                      (2, 2, 2), "Grain deformations")
    if np.any(np.abs(matrices) > 1e3):
        raise ValueError("Grain deformations must have stretches between 0.001 and 1000")
    singular = np.linalg.svd(matrices, compute_uv=False)
    if np.any(np.linalg.det(matrices) <= 0) or singular.min() < 1e-3 or singular.max() > 1e3:
        raise ValueError("Grain deformations must be nonsingular and orientation-preserving")
    translations = _array(np.zeros((2, 2)) if translations is None else translations,
                          (2, 2), "Grain translations")
    histories = normalize_grain_displacements(grain_displacements)
    if not isinstance(elements, (tuple, list)) or len(elements) != 2:
        raise ValueError("Choose one chemical element for each grain")
    atomic_numbers = tuple(atomic_number(element) for element in elements)
    if source not in ("grain1", "grain2", "boundary"):
        raise ValueError("TEM source must be grain1, grain2 or boundary; full lattice overlays are not specimens")
    if isinstance(arrangement, (bool, np.bool_)) or arrangement not in (1, 2):
        raise ValueError("TEM boundary arrangement must be 1 or 2")
    if source == "boundary":
        boundary = _array(boundary, (2, 2), "TEM grain boundary")
        direction = boundary[1] - boundary[0]
        length = float(np.hypot(*direction))
        if not np.isfinite(length) or length <= 1e-12:
            raise ValueError("Pick two distinct grain-boundary points before simulating the boundary")
        direction /= length

    with np.errstate(over="ignore", invalid="ignore"):
        size = np.array([width, height]) * a0
        half_size = np.array([width, height]) / 2
        model_center = center @ rotation
        bbox_size = 2 * (np.abs(rotation.T) @ half_size)
    if not np.all(np.isfinite(np.r_[size, model_center, bbox_size])) or np.any(size <= 0):
        raise GeometryLimitError("TEM field exceeds the supported coordinate range")
    # A far-away origin is harmless only while Float64 still resolves the crop.
    if np.any(np.abs(np.spacing(model_center)) > np.minimum(width, height) / 1024):
        raise GeometryLimitError("TEM view coordinates cannot resolve this field; reduce its center magnitude")

    positions, weights, numbers, grain_ids, layers = [], [], [], [], []
    grain_columns = [0, 0]
    grain_atom_counts = [0, 0]
    selected_grains = (0, 1) if source == "boundary" else (0 if source == "grain1" else 1,)
    for grain in selected_grains:
        geometry = crystal.geometries[grain]
        phase_weights = _phase_weights(geometry, a0 * crystal.scales[grain], thickness)
        columns = projected_columns(
            *bbox_size, (1 - 2 * grain) * angle / 2, center=model_center,
            deformation=matrices[grain], lattice=crystal.lattices[grain], axis=crystal.axes[grain],
            translation=translations[grain], displacements=histories[grain], scale=crystal.scales[grain],
            layers=np.flatnonzero(phase_weights),
        )
        # Subtract the view center before rotating to avoid multiplying a large
        # world offset and then cancelling it to recover a small image pixel.
        relative = (columns.positions - model_center) @ rotation.T
        # Canonicalize only roundoff at the four crop faces. Without this,
        # sin(pi/2) residuals can admit an upper-face atom and omit its lower
        # counterpart, giving five sites instead of four in a 2-by-2 SC crop.
        model_ulp = np.spacing(np.maximum(np.abs(model_center) + bbox_size / 2, 1.0))
        crop_roundoff = 8 * (np.abs(rotation) @ model_ulp + np.spacing(np.maximum(half_size, 1.0)))
        for axis in (0, 1):
            coordinate = relative[:, axis]
            coordinate[np.abs(coordinate + half_size[axis]) <= crop_roundoff[axis]] = -half_size[axis]
            coordinate[np.abs(coordinate - half_size[axis]) <= crop_roundoff[axis]] = half_size[axis]
        keep = np.all((relative >= -half_size) & (relative < half_size), axis=1)
        if source == "boundary":
            offset = columns.positions - boundary[0]
            signed = direction[0] * offset[:, 1] - direction[1] * offset[:, 0]
            # Equivalent lattice projections can differ by a few rounding bits
            # at the GB. Resolve only those bits, with the same tie owner for
            # both grains, rather than including a physical strip twice.
            uncertainty = 8 * np.spacing(np.maximum(1.0, np.max(np.abs(offset), axis=1)))
            signed[np.abs(signed) <= uncertainty] = 0
            if arrangement == 1:
                keep &= signed >= 0 if grain == 0 else signed < 0
            else:
                keep &= signed <= 0 if grain == 0 else signed > 0
        selected_layers = columns.layers[keep]
        selected_weights = phase_weights[selected_layers]
        grain_columns[grain] = len(selected_layers)
        grain_atom_counts[grain] = int(np.sum(selected_weights, dtype=np.int64))
        if sum(grain_columns) > MAX_TEM_COLUMNS:
            raise GeometryLimitError(f"TEM preview supports at most {MAX_TEM_COLUMNS:,} projected columns; reduce the field")
        if sum(grain_atom_counts) > MAX_TEM_ATOMS:
            raise GeometryLimitError(f"TEM preview supports at most {MAX_TEM_ATOMS:,} weighted atoms; reduce thickness or field")
        # The unit conversion itself can round a retained interior site to
        # the upper box edge. Keep the published coordinates half-open too.
        positions.append(np.minimum((relative[keep] + half_size) * a0, np.nextafter(size, 0)))
        weights.append(selected_weights)
        numbers.append(np.full(len(selected_layers), atomic_numbers[grain], dtype=np.int16))
        grain_ids.append(np.full(len(selected_layers), grain, dtype=np.int8))
        layers.append(selected_layers)

    metadata = {
        "source": source, "arrangement": int(arrangement) if source == "boundary" else None,
        "elements": list(elements), "thickness_angstrom": thickness,
        "lattice_constants_angstrom": [a0 * scale for scale in crystal.scales],
        "column_count": sum(grain_columns), "atom_count": sum(grain_atom_counts),
        "grain_columns": grain_columns, "grain_atom_counts": grain_atom_counts,
        "size_angstrom": size.tolist(), "view_center_a0": center.tolist(),
        "display_rotation_deg": float(display_rotation_deg), "all_axial_layers": True,
        "axial_origin_angstrom": [0.0, 0.0],
        "specimen_model": "Ideal unrelaxed cubic sites; in-plane deformation and manual shifts retained",
    }
    if source == "boundary":
        metadata["boundary_ownership"] = "G1 owns sites exactly on the dividing line"
    return ProjectedSpecimen(
        np.concatenate(positions), np.concatenate(weights), np.concatenate(numbers),
        np.concatenate(grain_ids), np.concatenate(layers), tuple(map(float, size)), metadata,
    )
