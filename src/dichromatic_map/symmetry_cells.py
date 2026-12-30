"""Complete a selected GB return by symmetry, without fitting a new lattice.

A GB fixes a direction, not an atom. The layer-zero origins anchor both
polygons, including existing whole-grain shifts. Only the two integer steps
of the selected return define the first edge. Never substitute its midpoint,
the ideal L t or a reduced m:n ratio for these material translations.
"""

from numbers import Real

import numpy as np

from .cells import bases, determinant, reduce_cell, validate_cell_vertices
from .completion import _symmetry_steps
from .matching import COINCIDENCE_TOLERANCE_FACTOR, DEFAULT_LOCAL_DISTANCE
from .motif import read_motif
from .recurrence import _step


def _competitors(geometry, basis, projected):
    """Reduced basis and cosets of possible competitors to a layer-zero atom.

    Homophase near-pair matching is strictly same-layer. For unrelated grains
    the existing projected-column convention includes all axial phases.
    """
    unit = np.eye(2, dtype=np.int64)
    _, _, reduced = reduce_cell(unit, unit, basis)
    offsets = np.zeros((1, 2))
    if projected:
        cartesian = geometry.layer_offsets_half_indices @ geometry.frame[:, :2] / 2
        offsets = np.linalg.solve(geometry.planar_basis, cartesian.T).T @ basis.T
    return reduced, offsets


def _nearest(deltas, basis, offsets):
    """Is the proposed atom the unique closest to each displaced partner?

    In a Gauss-reduced basis u,v (u shorter), the Voronoi cell has
    |x·u| <= |u|²/2 and |x·v| <= |v|²/2. Since |u·v| <= |u|²/2,
    both fractional coordinates of x have magnitude at most one. Thus a
    3x3 stencil about rounded coordinates covers every closest site per
    coset. Exclude the proposed atom itself. A tie is left for manual review.
    """
    local = deltas[:, None, :] - offsets
    center = np.rint(local @ np.linalg.inv(basis).T)
    shifts = np.indices((3, 3)).reshape(2, 9).T - 1
    indices = center[:, :, None, :] + shifts
    distances = np.linalg.norm(local[:, :, None, :] - indices @ basis.T, axis=-1)
    distances[:, 0, :][np.all(indices[:, 0] == 0, axis=-1)] = np.inf
    gap = np.linalg.norm(deltas, axis=1)
    margin = 64 * np.finfo(float).eps * np.maximum(1., gap)
    return np.min(distances, axis=(1, 2)) > gap + margin


def _candidate(crystal, motif, basis, competitors, first, second, description, cutoff):
    # The layer bases are positively oriented. A shared cell requires
    # nonzero signed areas with the same handedness in both grains.
    counts = [determinant([u, v]) for u, v in zip(first, second)]
    if counts[0] * counts[1] <= 0:
        return None
    atoms = list(map(abs, counts))
    u, v = (np.einsum("gij,gj->gi", basis, edge) for edge in (first, second))
    origin = motif.shifts
    polygons = np.stack((origin, origin + u, origin + u + v, origin + v), axis=1)
    try:
        for shape in (*polygons, polygons.mean(axis=0)):
            validate_cell_vertices(shape)
    except ValueError:
        return None

    delta = polygons[0] - polygons[1]
    distances = np.linalg.norm(delta, axis=1)
    exact = distances <= COINCIDENCE_TOLERANCE_FACTOR
    near = ((distances <= cutoff) & _nearest(-delta, *competitors[0])
            & _nearest(delta, *competitors[1]))
    paired = exact | near
    # As in manual two-point completion, the seed must consist of two
    # matching sites. The generated corners are certified lattice sites
    # even when they lie outside the local pairing cutoff.
    eligible = bool(paired[:2].all())
    steps = [_step(geo, k, sub)[1] for geo, k, sub in
             zip(crystal.geometries, second, ("₁", "₂"))]
    lines = [
        f"G1 second edge   {steps[0]}",
        f"G2 second edge   {steps[1]}",
        f"Layer counts   {atoms[0]} / {atoms[1]}",
        "Gaps C1–C4 (a₀)   " + " · ".join(f"{v:.5g}" for v in distances),
    ]
    if exact.all():
        lines.append("All four pairs coincide within numerical tolerance.")
    elif paired.all():
        lines.append(f"All four pairs match within {cutoff:g} a₀.")
    else:
        missed = ", ".join(f"C{i+1}" for i in np.flatnonzero(~paired))
        lines.append(f"Unmatched at {cutoff:g} a₀   {missed}")
        lines.append("Check the gaps at the generated corners." if eligible else
                     "Preview only. The first edge needs two matching sites.")
    return dict(label=description, summary="\n".join(lines), vertices=polygons.tolist(),
                k1=second[0].tolist(), k2=second[1].tolist(), steps=steps, atoms=atoms,
                sources=["CSL" if same else "symmetry" for same in exact],
                distances=distances.tolist(), paired=paired.tolist(), eligible=eligible,
                diagonal=float(np.linalg.norm(u + v, axis=1).max()))


def symmetry_cells(crystal, angle_deg, deformations, boundary, reference, *,
                   translations=None, grain_displacements=None, cutoff=DEFAULT_LOCAL_DISTANCE):
    """Return all distinct nondegenerate symmetry placements for a GB return.

    Each grain's C1 is its own layer-zero origin. C1→C2 is the selected
    translation and C1→C4 its symmetry partner. Opposite placements differ
    in C3 and C4. Counts are exact half-open indices in each layer, with no
    side or visibility clipping. Candidates need not be primitive or exact.
    """
    if isinstance(cutoff, bool) or not isinstance(cutoff, Real) or not 0 < cutoff <= .5:
        raise ValueError("Local pair distance must be in (0, 0.5] a₀")
    motif = read_motif(crystal, angle_deg, deformations, boundary, reference, 0,
                       translations, grain_displacements)
    first = np.asarray([reference["k1"], reference["k2"]], dtype=np.int64)
    gradients = np.asarray(deformations, dtype=float)
    original = bases(angle_deg, crystal)
    current = gradients @ original
    competitors = [_competitors(geo, matrix, not crystal.homophase)
                   for geo, matrix in zip(crystal.geometries, current)]
    candidates = []
    seen = set()
    for second, description in _symmetry_steps(angle_deg, crystal, original, first, gradients):
        key = tuple(second.ravel())
        if key in seen:
            continue
        seen.add(key)
        candidate = _candidate(crystal, motif, current, competitors, first, second, description, cutoff)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        return dict(message="No independent symmetry edge in both grains. "
                            "Pick three manual vertices for parallelogram completion.", candidates=[])
    # For opposite placements of the same basis, prefer the closer C3.
    # Sorting by the printed mirror angle would change the default on rotation.
    candidates.sort(key=lambda c: (-sum(c["paired"]), sum(c["atoms"]), round(c["diagonal"], 10)))
    message = "From each grain’s layer-zero origin. "
    if not crystal.homophase:
        message += "Pairing uses projected columns. "
    message += "Symmetry preview only. No strain applied."
    return dict(message=message, candidates=candidates)
