# Algorithms and implementation

[中文](../zh/development.md) · [User guide](README.md) · [Project home](../../README.md)

This document describes the numerical algorithms, data conventions and execution model of
DichromaticMap. Mathematical vectors below are column vectors; NumPy point arrays store one
point per row, so corresponding matrix operations use a transpose.

## 1. Modules, data and coordinates

| Module | Responsibility |
| --- | --- |
| [crystal.py](../../src/dichromatic_map/crystal.py) | Integer axes, primitive layer geometry, per-grain `Bicrystal`, projected columns and vector coordinates |
| [matching.py](../../src/dichromatic_map/matching.py) | Exact displayed coincidences, rational common cells and local pairs |
| [cells.py](../../src/dichromatic_map/cells.py) | Cell reduction, polygon membership and full-region atom counts |
| [strain.py](../../src/dichromatic_map/strain.py) | Selected-cell fitting and strain tensors |
| [compute.py](../../src/dichromatic_map/compute.py) | Worker entry points, executors and task management |
| [state.py](../../src/dichromatic_map/state.py) | Parameters, geometry, selections, deformations and result state |
| [appearance.py](../../src/dichromatic_map/appearance.py) | Qt-free grain colors, unique marker identifiers, per-layer size scales, validation and resizing |
| [session.py](../../src/dichromatic_map/session.py) | Versioned session archive, validation and atomic persistence |
| [exports.py](../../src/dichromatic_map/exports.py) | Recomputed count, vector and strain CSV tables |
| [vectors.py](../../src/dichromatic_map/vectors.py) | Shared P1→P2 measurement: displacement, full and in-plane grain coordinates and readout lines |
| [ui/session.py](../../src/dichromatic_map/ui/session.py) | File dialogs, control synchronization and session restoration |
| [ui/window.py](../../src/dichromatic_map/ui/window.py) | Interaction, validation, task dispatch and result application |
| [ui/plot.py](../../src/dichromatic_map/ui/plot.py) | Display transforms, buffered rendering, overlays and export |
| [ui/controls.py](../../src/dichromatic_map/ui/controls.py) | Controls and visual resources |
| [ui/markers.py](../../src/dichromatic_map/ui/markers.py) | Shared marker paths, layer icons and grain edge colors |

The numerical modules use NumPy without importing Qt. `PatternState`, `ComputeSession`,
`ControlDock` and `PatternPlot` hold separate parts of a viewer session; the window coordinates them.

- `CrystalGeometry` stores the reference frame, primitive planar basis, layer offsets and axial repeat.
- `ProjectedGrain` contains `positions: (N,2)`, `layers: (N,)`, `half_indices: (N,3)` and a layer count.
- `LocalPairs` retains both actual endpoint arrays and the layer of each pair. Midpoints are derived data.
- `StrainedCell` contains two integer cell matrices, two deformation gradients and common cell vectors.
- `SelectedCellStrain` also stores uniform translations, transformed vertices, the cell origin,
  alignment residual, polar rotation angles and principal stretches.
- `CellAtomCounts` stores counts by grain and layer, separate grain areas and per-grain half-open availability.

Positions, widths, translations and distances are normalized by the reference lattice constant a₀.
Areas use a₀². Integer `half_indices` instead represent coordinates in units of a₀/2.
Changing the displayed physical lattice constant does not rescale the normalized geometry.
Deformation gradients and strains are dimensionless; API angle arguments are in degrees.

`geometry.frame` has columns `(ex, ey, ez)`: the analysis axes expressed in reference cubic
coordinates, with `ez` along the tilt axis. Thus a cubic half-index row `h` projects as
`(h / 2) @ frame`. A layer identifies an axial phase within one repeat, rather than a second
atom species or an independently repeated slab.

## 2. Integer lattice and layer construction

Implementation: `get_geometry`, `plane_integer_basis` and `extended_gcd` in
[crystal.py](../../src/dichromatic_map/crystal.py).

The axis parser reduces an integer triple `d = (h,k,l)` by its greatest common divisor.
It rejects the zero vector and reduced components with absolute value above 64.
Let `D = d·d`. A transverse unit vector is constructed by crossing a reference direction
with `d / sqrt(D)`; the second transverse vector completes a right-handed orthonormal frame.

SC, FCC and BCC each describe a Bravais point lattice with one atom per primitive
cell. There is no additional atom-basis or chemical-species array. The columns of
the primitive translation matrices below are expressed in half-index units (a₀/2):

```text
          [0 1 1]             [2 0 1]             [2 0 0]
T_FCC =   [1 0 1]    T_BCC =  [0 2 1]    T_SC =   [0 2 0]
          [1 1 0]             [0 0 1]             [0 0 2]
```

For the integer row `r = dᵀ T`, extended Euclidean steps construct a unimodular integer matrix
`U` with `r U = (g,0,0)`, where `g = gcd(r)`. The last two columns of `T U` form an integer
basis `H` for translations perpendicular to the axis. Gauss reduction shortens this basis
using integer column operations; its sign is chosen so the projected basis has positive determinant.
With `C = geometry.frame`, the normalized planar basis is `P = C[:, :2]ᵀ H / 2`.

The shortest axial lattice translation has half-indices `κ d`, where:

- FCC uses `κ=1` when `h+k+l` is even, otherwise `κ=2`.
- BCC uses `κ=1` when all three components have the same parity, otherwise `κ=2`.
- SC uses `κ=2`: all reference half-indices are even, so the physical repeat is `a₀ d`.

The number of phases, axial repeat length and spacing are:

```text
L = κ D / g,       H_axial = κ sqrt(D) / 2,       s = g / (2 sqrt(D)).
```

For SC, the reduced axis has `gcd(d)=1`, hence `g=gcd(2d)=2`. Therefore
`L=D`, `H_axial=sqrt(D)` and `s=1/sqrt(D)` in normalized units. The [100], [110],
[111] and [112] layer counts are 1, 2, 3 and 6. SC uses the same integer-plane
construction, phase offsets and resource limits as FCC/BCC.

The first column of `T U` generates successive layer offsets. Integer planar translations
bring each offset back into the planar fundamental parallelogram without changing its axial height.
The implementation rejects geometries requiring more than 256 phases. Geometry arrays are
read-only and cached by normalized lattice and axis, with up to 64 cached geometries.

`projected_columns(..., layers=...)` enumerates only the requested axial phases,
preserving physical layer IDs and the total layer count. Selected-layer cell
counts use this path. `ProjectedGrain.layer_selections()` caches layer slices or
stable indices for matching and plotting, avoiding repeated scans of every atom
for every layer. In-place changes to externally supplied layer arrays invalidate
the index; callers obtain the mapping once before their layer loop.

### Fixed-axis misorientation range

The reference angle input uses the symmetry of the undeformed cubic lattice.
SC, FCC and BCC have the same proper cubic point group: the 24 signed permutation
matrices with determinant +1. For the reduced integer axis `d`, count the matrices
`S` satisfying `S d = d` exactly. This directed-axis stabilizer has order `n`;
operations sending `d` to `-d` are not counted as rotations about `d`.

```text
rotation period = 360° / n
input interval  = [0°, 180° / n]
```

The second line also identifies `theta` and `-theta` by exchanging the grains.
The ⟨100⟩, ⟨110⟩ and ⟨111⟩ families have orders 4, 2 and 3, respectively, so the
input maxima are 45°, 90° and 60°. All other cubic axes, including ⟨112⟩, have
order 1 and use 180°. The cubic rotation orders are illustrated in the
[IUCr teaching pamphlet, *Projections of cubic crystals*](https://www.iucr.org/what-we-do/education/pamphlets/projections-of-cubic-crystals).
Sign changes, integer rescaling and index permutations are handled through the
axis parser and symmetry calculation, without relying on menu labels.

This is a reduction within the chosen fixed-axis rotation family, not a global
cubic disorientation minimization that can change the axis representation.
Every valid supported cubic axis has a computable order. The general 0–180°
interval is also the fallback when crystal symmetry information is unavailable.
The public `misorientation_range(axis="110", lattice="FCC")` helper returns an
immutable `AngleRange(maximum_deg, period_deg, symmetry_order)`; for an unknown
lattice it returns `(180.0, None, None)` without claiming a known rotation period.
Axis validation still applies, and geometry construction still rejects unsupported
lattices.

The GUI number field, slider, range hint and preset list use the same upper
bound. Command-line angle validation rejects values outside that bound rather
than folding them into the interval. The numerical geometry and rotation
functions continue to use their supplied angles without this UI restriction.

CSL menu presets use integer quaternions `(m, n d)` and
`theta = 2 atan2(sqrt(D) n, m)`. For primitive quaternions, preset Σ is the odd part of
`m² + D n²`. The [100]/[110] menus have selected entries; other axes use a bounded low-Σ menu.
All menus are limited to the corresponding fixed-axis input interval; for example,
the [100] Σ5 entry is approximately 36.87°, while its complementary 53.13° angle
is outside the 0–45° interval. The menu and its display-angle matching tolerance
do not establish exact cell commensurability.

## 3. Generating a finite projected region

Implementation: `projected_columns` in [crystal.py](../../src/dichromatic_map/crystal.py).

For grain rotation `phi`, planar deformation `F`, uniform translation `t` and layer half-index
offset `o_l`, define:

```text
B = F R(phi) P
b_l = F R(phi) (C[:, :2]ᵀ o_l / 2) + t
x(n,l) = B n + b_l,                   n in Z².
```

The two grains use `phi = +theta/2` and `-theta/2`. Display rotation is applied later and
is absent from this formula.

For each layer, the algorithm maps the four requested rectangle corners through `B⁻¹`,
subtracting `b_l` first. Floors/ceilings of these integer-coordinate bounds, padded by one
index, define the candidate mesh. The final `(ny,nx,2)` coordinate array is filled directly
by broadcasting one-dimensional index ranges. It preserves row-major enumeration while
avoiding two intermediate dense mesh arrays.

Candidates are projected, cropped against the requested rectangle and assigned reference
half-indices `H n + o_l`. Rotation, strain and translation affect positions, while these
reference indices remain unchanged. The edge tolerance is
`1e-10 * max(1, max(abs(rectangle_corners)))` in normalized coordinates.

The allocation guard counts candidate mesh entries across all layers, before cropping;
it allows at most 250,000 candidates per grain. Enumeration scales with the inverse-projected
planar area and layer count, rather than a surrounding three-dimensional crystal volume.

### Ordered whole-grain and regional translations

`displacements.py` validates per-grain histories stored in
`PatternState.grain_displacements`. Each operation contains `delta=[dx,dy]`
and either `bounds=null` (whole grain) or `[xmin,xmax,ymin,ymax]` (closed rectangle).
The physical position is first computed as `F R x_reference + t`, then each
operation is evaluated in sequence on the current analysis coordinates / a₀.
Reference half-indices and axial phases remain unchanged. Limits are 64 moves
per grain and absolute input coordinates at most 10⁸ a₀.
Forward selection and inverse enumeration share an eight-ULP boundary margin
(at a coordinate scale of at least one), so roundoff in independently
reconstructed atom positions cannot change membership at a rectangle edge.

Projection inverts the move history to find source rectangles for the desired
crop. For a local move, these are the unchanged portion outside the selection
and the shifted-back crop intersected with the selection. Separate rectangles
avoid allocating the space between a distant source and destination; the
inverse history is limited to 512 rectangles. Enumeration uses the existing
candidate budget, deduplicates by reference identity, applies the full history
and crops the final positions. Distinct atoms that land on the same coordinate
remain distinct. `count_cell_atoms` uses this same enumeration independently
of viewport buffers. Cache signatures include both histories.

The UI records rectangles in analysis coordinates, inverse-rotating click
positions when the display is rotated. Moves clear stale atom/cell selections
and fitted-cell metadata while retaining the affine base. Manual shifts
disable periodic-cell overlays, symmetry completion and strain fitting;
same-layer exact matching and local near matching use the displaced positions.
Transient selection rectangles are omitted from atoms-only exports and sessions.
Numerical CSVs record the operation order and bounds; uniform strain tensors
describe the affine base, not the discontinuity at a local move boundary.

## 4. Exact displayed sites and exact common cells

Both algorithms are in [matching.py](../../src/dichromatic_map/matching.py), but answer
different questions.

### Displayed coincidence sites

`same_layer_coincidence_sites` separates the input arrays by layer. With spatial tolerance
`tau` (the viewer uses `1e-6`), it assigns positions to `floor(x/tau)` bins. Each pair of bin
coordinates is packed into one 64-bit key using the low 32 bits of each coordinate.
The second grain's keys are sorted. Unresolved first-grain sites query their own bin and
eight neighbors, then accept a candidate only if its squared Euclidean distance is at most `tau²`.
The displayed marker is the mean of the two matched positions.

This fast detector assumes tiny bins relative to same-layer lattice spacing. It checks the
first occupant found for each queried key; it is not an exhaustive multi-occupant radius search.
Packed keys can alias at very large bin separations. The distance check rejects false matches,
but another occupant may then be missed. The algorithm should not be treated as a general
large-radius matcher or a guarantee for arbitrary coordinate ranges.

These markers describe finite-tolerance coincidences in the supplied region. Their presence
alone does not certify a primitive periodic cell.

### Rational, layer-preserving common cell

`exact_csl_cell` approximates `tan(theta/2)/sqrt(D)` by a reduced rational `n/m`.
The `max_denominator` parameter bounds both primitive coefficients `m` and `n`
(default 128), preventing an arbitrarily large numerator near 180°. It accepts
the rational only if its reconstructed angle differs by at most `1e-9` degrees.
An unrecognized angle returns `None`; a mathematically commensurate rotation
can remain unrecognized when its coefficients exceed the bound. The full 0–180°
interval is supported: 0° and 180° use exact endpoint quaternions `(1, 0)` and
`(0, d)`, respectively, without evaluating the singular tangent at 180°.

The quaternion rotation is constructed as an integer numerator and denominator. Projecting
it into the primitive planar basis gives the rational matrix `B2⁻¹ B1 = A/q`, where
`B1 = R(theta/2) P` and `B2 = R(-theta/2) P`. The required integer translations satisfy:

```text
A z = 0 (mod q),     z in Z².
```

`congruence_kernel` intersects these congruences row by row using extended gcd and integer
basis changes. It does not require every coefficient to have a modular inverse. Large
intermediate products use Python integer arithmetic through object arrays.

For the kernel basis `M1`, compute `M2 = A M1 / q`. `reduce_cell` applies identical integer
column operations to `M1`, `M2` and the common vectors. Finally, `B1 M1` must equal `B2 M2`
with absolute tolerance `1e-8` and zero relative tolerance.

The result is primitive in the plane preserving the A phase. It is not necessarily a primitive
three-dimensional CSL cell; its atom counts are not a general definition of Σ. Results are
cached with a bounded 256-entry cache.

## 5. Local mutual-nearest matching

Implementation: `_nearest_in_radius` and `local_near_pairs` in
[matching.py](../../src/dichromatic_map/matching.py).

The cutoff `r` must satisfy `0 < r <= 0.5`; its default is 0.1 a₀. Each layer is processed
independently. Bin coordinates are measured relative to the common minimum of both point sets.
Within an overflow-checked padded rectangle, the bin `(ix,iy)` is encoded as one scalar integer:

```text
stride = max_iy + 3
key = ix * stride + iy + stride + 1.
```

Padding prevents neighboring rows from sharing a key. If the complete key range would exceed
signed 64-bit storage, lookup falls back to structured pairs of full 64-bit coordinates.
This fallback is specific to local matching, not the exact-site hash above.

Sorting records each unique bin's start and occupant count. Queries run in batches of 8,192
points and use one binary search per neighboring bin. Every occupant in all nine bins is
considered. The nearest candidate must lie within the cutoff; equal squared distances are
resolved by the candidate's lexicographic `(x,y)` order.

The query runs in both directions. A pair survives only when both endpoints select each other.
Exact coincidences participate in this assignment, then pairs with separation at or below
`exact_tolerance` (default `1e-6`) are removed from the local overlay. Thus an exact neighbor
cannot be bypassed to create another near pair. Inputs and atom positions are not modified.

The algorithm avoids allocating a complete pairwise distance matrix. Its cost still depends
on bin occupancy; dense bins require more candidate comparisons. Local pairs neither move
atoms nor establish periodic translations.

Manual cell vertices store copies of both atom endpoints when picked. Changing
the local cutoff refreshes candidate markers while preserving these vertices,
counts and the current picking mode, including when a smaller cutoff hides a
selected pair. Leaving local matching still invalidates selections using local
pairs. `manual_local_cutoff` records the cutoff at the most recent local-vertex
pick; it is not a validity condition for saved vertices.

### Manual cell completion

`completion.cell_completion_candidates` accepts two or three paired vertices
in unstrained analysis coordinates, verified against the selected layer's
offset and integer planar lattice coordinates. For two vertices it enumerates
signed cubic coordinate permutations preserving the axial line, projects them
into the plane, and checks membership in the projected cubic groups of both
grains. For example, a rectangular SC [125] layer has mirrors that do not
extend to cubic operations preserving the [125] line. Each accepted map must
have integer lattice coefficients with determinant ±1 in both grains.
Operations may preserve grain labels or exchange them: the second edges are
`bg=S ag` or `b1=S a2, b2=S a1`, respectively. These vector operations start at
each grain's own picked atom, retaining nonzero-layer offsets and shifted origins.

The corners are `p`, `p+a`, `p+a+b`, `p+b`. Three perimeter vertices instead
give `p4=p1+p3-p2` in each grain. Integer-coordinate construction bypasses the
overlay distance cutoff without snapping to other atoms. Degenerate cells,
opposite grain orientations and duplicates are removed. Areas are unstrained;
atom counts are absolute integer determinants for one selected layer.
Candidates need not be primitive or exhaustive.

Each candidate is evaluated with `strain_selected_cell` under the current
strain and rotation limits, including the pure symmetric solve at 0°.
Fit failures remain visible with reasons. This least-change fit is not an
exhaustive feasibility test or an elastic-energy minimum. A separate GUI
preview accepts only passing candidates, adding vertices without applying
strain. Cancel preserves the partial selection. A geometry/selection/limits
key prevents stale previews from overwriting later state. Generated
noncoincident vertices retain `symmetry` or `closure` provenance through
count, undo, session saving and strain/restore.

Completion availability depends on two or three selected vertices and the
original lattice geometry, independently of the Near-CSL toggle.
Exact CSL selections use the same completion pipeline and retain `CSL` labels
for coincident generated pairs. They do not require applying a strain fit.

## 6. Periodicity and local registry

A local match measures a separation at the current coordinates. A collection of
such matches, even at the four corners of a parallelogram, does not establish
periodicity. For in-plane bases B1 and B2 and integer matrices M1 and M2 of
full rank, an exact layer-preserving common cell requires `B1 M1 = B2 M2`.
After a selected-cell fit this condition applies to the transformed bases
`F1 B1` and `F2 B2`. Translations set the origin and cancel in edge differences.
Only the explicit fit changes the lattice. It does not evaluate elastic energy.
## 7. Fitting a selected four-pair cell

Implementation: `strain_selected_cell` and `strain_tensors` in
[strain.py](../../src/dichromatic_map/strain.py).

The input is two `(4,2)` polygons of actual grain endpoints, not their shared marker midpoints.
Each polygon must be convex and ordered around its perimeter. Transforming the vertices back
through each unstrained grain basis, then subtracting the selected layer's phase offset, must
recover integer indices within `1e-7` a₀. Cell edge determinants must have compatible signs.

For original grain centroids `cg`, let `ag,i = xg,i - cg`. The fit minimizes
`||F1-I||_F² + ||F2-I||_F²` under all four centered equalities `F1 a1,i = F2 a2,i`.
Normally all four entries of each gradient are free, giving eight equations in eight unknowns.
A rotation limit of exactly zero switches to symmetric gradients and six Frobenius-scaled
unknowns. Both variants use `numpy.linalg.lstsq` with `rcond=1e-11`.

The original least-change solution is kept unchanged whenever it satisfies both
limits. Otherwise, up to 4096 Dykstra projection iterations alternate the exact
affine vertex equalities and bounded polar deformations, using the same `1e-11`
rank cutoff. The zero-rotation problem is convex: the symmetric gradients have
eigenvalues in `[1-p/100, 1+p/100]`. With rotation allowed the lower singular-value
bound is nonconvex, so this is a bounded feasibility attempt, not a proof of
infeasibility or a global constrained optimum. A stationary failed iteration
terminates early. Every proposed fallback independently passes all original
stretch, rotation, vertex and common-edge checks before it can be applied.
For example, SC [100] squares of side 49 and 51 admit stretches 1.02 and 0.98
at a 2% limit, despite the unconstrained least-change fit needing 2.039184%.

The common target centroid is `c=(c1+c2)/2`, so each grain receives the uniform translation
`tg = c - Fg cg`. These translations are essential when the selected cell is away from the
origin or belongs to a shifted axial phase.

For general gradients, an SVD gives `F=R U`: singular values are principal stretches and the
orthogonal factor is the polar rotation. Principal strains are `stretch-1`, not eigenvalues
of a nonsymmetric `F`. The function rejects a nonpositive determinant, a minimum stretch at
or below `1e-10`, strain above `p/100+1e-12`, or rotation above the per-grain limit plus `1e-9` degrees.
The defaults are 2% strain and 1° rotation per grain; the maximum allowed rotation limit is 5°.

All four transformed vertex pairs must agree within `1e-8` a₀, and common cell edges must agree
componentwise within `1e-8`. The common origin is the transformed first vertex. The returned
cell need not be the smallest possible common cell. The UI applies the same gradients and
translations to whole grains, regenerates atoms and reruns exact detection.

Green–Lagrange strain is `E=(FᵀF-I)/2`. The readout also transforms this tensor into each
reference cubic grain frame. Polar rotation, engineering principal strain, Green–Lagrange
strain and area change `det(F)-1` are distinct reported quantities.

## 8. Full-region counting and three-dimensional vectors

### Polygon and half-open counts

Implementation: `validate_cell_vertices`, `cell_membership`, `count_cell_atoms` in
[cells.py](../../src/dichromatic_map/cells.py).

The counting input can be one common `(4,2)` polygon or separate `(2,4,2)` grain polygons.
Each grain is regenerated over its polygon's full bounding rectangle with a small margin,
using the current deformation and translation. A selected layer is filtered before polygon
and corner distance tests. `layer=-1` retains all layers; the GUI passes the selected layer.
The candidate allocation guard remains active, so an oversized region raises an error instead
of reporting an incomplete count.

Convexity requires consistently oriented consecutive edge turns. Signed distances to all
four edges classify interior points (`distance > eps`) and closed-region points
(`distance >= -eps`), where `eps=1e-8 * max(1, longest_edge)`. Boundary is closed minus interior.
Clockwise and counterclockwise vertex order are both supported.

For a parallelogram, solve `x=C1 + u(C2-C1) + v(C4-C1)`. The half-open cell is `0<=u,v<1`;
the implementation uses lower bounds `-eps_uv` and strict upper bounds `1-eps_uv`, with
`eps_uv` scaled by the inverse basis row norms. Corners and other retained boundary points
are counted separately. For a non-parallelogram, only interior and closed-boundary counts
are meaningful. Check `half_open_available` separately for each grain.

Optional GB filtering uses the sign of the directed B1→B2 cross product with tolerance `1e-9`.
It is independent of layer display switches and the viewport. `numpy.bincount` accumulates
per-layer totals. Areas use a translation-stable shoelace formula on vertices relative to C1;
unequal grain areas are kept separate. Polygon shape alone does not certify periodicity.

### Vector coordinate representations

Implementation: `crystal_vector_coordinates` and `format_direction_components` in
[crystal.py](../../src/dichromatic_map/crystal.py); `measure_vector` and
`vector_readout_lines` in [vectors.py](../../src/dichromatic_map/vectors.py), shared by
endpoint selection in [ui/window.py](../../src/dichromatic_map/ui/window.py) and the
browser bridge's `vector` action.

The displacement `d` is built from current atom endpoints and is already divided by a₀.
Its axial component includes the two layer heights and the selected periodic image of P2:
`dz = (l2-l1) s + k H_axial`. The image index chooses a representative of the same column;
it does not add sample thickness.

For a grain reference rotation `phi`, let `Q=R3(phi) Cᵀ` map cubic coordinates to the analysis
frame. Extend the planar gradient by leaving the axial direction unchanged to obtain `F3`.
Let `Rpolar` be its polar rotation. Then:

```text
O = Rpolar Q            current = Oᵀ d
B = F3 Q               lattice = solve(B, d).
```

The in-plane component `d∥ = (d_x, d_y, 0)` is expressed with the same `O` and `B`. When
`|d_z| > 1e-9` (different layers, or a nonzero axial image), the readout lists `full` and
`in-plane` entries for every representation, including the `[uvw]` forms, and the length line
adds `|Δxy|` and `Δz`; otherwise the full vector is in-plane and only one entry appears.
`vector_readout_lines` returns identical lines for the desktop window and the browser; a line
tagged with a grain is drawn in that grain's current color, as are the P1/P2 labels. The browser
appends the displayed cross-grain `View Δxy` line itself, because display rotation does not reach
the bridge.

`current` contains physical displacement components in transported orthonormal cubic axes;
`lattice` contains coefficients in the deformed conventional lattice basis. The displacement
must not be deformed or divided by a₀ again. Cross-grain endpoints include both grains'
transforms and translations before either coordinate representation is computed.

Direction formatting retains rational expressions only when all components match to `1e-10`,
the common denominator is at most 48 and reduced indices do not exceed 256. Otherwise it
prints real-valued approximate components instead of inventing Miller indices. Display
rotation affects the projected arrow but not these grain-frame quantities.

## 9. Rendering, picking and asynchronous execution

Implementation: [compute.py](../../src/dichromatic_map/compute.py),
[ui/plot.py](../../src/dichromatic_map/ui/plot.py) and
[ui/window.py](../../src/dichromatic_map/ui/window.py).

The plot retains atoms in a rectangle enlarged by a factor of 2.0 around the model-space
viewport. Near-pair mode ensures at least a `2r` neighborhood beyond visible points for both
directions of mutual matching; buffer dimensions are at least the visible dimension plus
`4.4r`. Pair midpoints within `2r` of a buffer edge are excluded from picking and overlays.
Moving outside the usable interior schedules a replacement buffer.

Display rotation applies a separate 2D transform. Mouse positions are mapped back to model
coordinates for picking. Independent grain/layer masks filter atoms; exact and local overlays
require the layer to be visible in both grains. Local visibility checks both original endpoints
against the GB sides, not just the midpoint. A manual cell stores its layer and actual paired
vertices, keeping its counting geometry independent of later display filters.

### Plane traces

[guides.py](../../src/dichromatic_map/guides.py) enumerates the 24 proper cubic rotations
of each family and merges opposite normals. For each grain, the exact integer zone
law `z·h = 0` selects planes containing its viewing axis z. In the reference cubic
frame the plane normal is parallel to h. Reduce `t = z × h` by the component gcd
and choose the first nonzero sign positive. These geometric orientations are
independent of diffraction extinctions and do not specify translation lengths.

For `P = geometry.frame[:, :2].T`, the displayed trace is parallel to
`R_display F_g R(φ_g) P t` and perpendicular to the deformed reciprocal normal
`R_display F_g⁻ᵀ R(φ_g) P h`. For the unrotated [110] view the slopes are ±√2
for {111} and ±1/√2 for {112}. The shared anchor is a fixed analysis point,
independent of grain translations and display rotation.

Each line has period 180°. For its current display angle α, the turn to target β
(0° or 90°) is `(β − α + 90°) mod 180° − 90°`, choosing −90° at a tie.
The display angle retains floating-point precision independently of slider resolution.

### Grain reference axes

The floating grain reference axes use the two transverse unit directions in
`geometry.frame[:, :2]`, expressed as crystal direction labels `[uvw]`. They are
perpendicular to the viewing axis and to each other; for [110] they are parallel
to `[-1 1 0]` and `[0 0 1]`. `in_plane_reference_directions` derives their signed
integer labels by cross products followed by greatest-common-divisor reduction;
the labels describe directions, not primitive translation lengths.
`in_plane_reference_axes` uses the two unit basis vectors as their normalized
reference-plane components. For grain `g`, the displayed arrow directions are

```text
v_g,i = R_display R_polar(F_g) R(phi_g) e_i,
phi_1 = +theta/2,    phi_2 = -theta/2,    i = 1, 2.
```

Using only the polar rotation of `F_g` keeps both arrows orthogonal. Applying
`F_g` directly would draw the sheared/stretched lattice directions, which is a
different quantity from this orientation reference. The overlay is anchored to
the lower-left viewport with a fixed screen size, independently of the model
origin and atom positions. Both grain frames share one fixed origin, with the
selected grain colors (blue and orange by default) distinguishing them and no
G1/G2 headings. The layout reserves space
for the arrows and `[uvw]` labels independently of the current angle, so rotation
does not recenter or resize the panel. Pan and zoom preserve its placement and
size; geometry, reference angle, deformation and display rotation determine the
arrow directions. `Grain reference axes` controls visibility, and the vector readout
reserves space above it while visible. Enabled axes are included in normal plot export;
clean PNG export omits them.

The plot reuses local-pair scatter data, links, transformed midpoints and distances when only
the viewport changes. The cache key includes pair-object identity, local-mode state, display
rotation, shared layer visibility, GB endpoints and sides, geometry validity, buffer bounds
and cutoff. Pair updates replace result objects. Mutating their arrays in place would bypass
the identity check and is not the update protocol used by the viewer.

Marker sizes update only when the calculated diameter changes; rebuilding layer items resets
that cache. Visible counts reuse already filtered, rotated scatter coordinates. Panning still
updates visible statistics and annotations; it does not eliminate pixel painting or buffer generation.

Lattice previews, grain generation and manual counts use
background threads, bounded by the configured `CPU workers` limit.
Exact and local matching choose a background thread or a shared `spawn` process pool
according to workload. A first large multilayer match uses threads, then warms the
process pool in the background; later large matches use it once ready. Warmup failures
retain the thread path, and changing workers or closing the window cancels warmup.
Matching jobs receive only their bounded group of layers,
avoiding repeated full-grain transfers. If available, `threadpoolctl` restricts each
process worker's internal BLAS pool to one thread. Thread tasks share one temporary
limit, restore the caller's setting after the last of them, and release threadpoolctl's
OpenBLAS ownership so an embedding program can still configure NumPy from its own
thread. The small selected-cell fit remains synchronous.

Viewer geometry signatures and count-request keys prevent stale results
from replacing current state.

The browser keeps transferred Float64 buffers as dense rows and reuses typed selection
indices and screen-coordinate buffers during navigation. For at least 12,000 visible atoms,
WebGL 2 can draw circles and diamonds in their original paint order, then composite them
into the Canvas plot. Unsupported symbols, devices and lost contexts use Canvas.
Only final pixel coordinates are converted to Float32; numerical geometry, identities,
filtering and picking retain Float64 values. Visibility revisions invalidate GPU uploads
after navigation or selection changes. Normal PNG includes the composed plot; clean PNG
uses the Canvas atom renderer and omits analysis overlays.

These resource bounds, candidate sampling and numerical tolerances are part of the implemented
algorithm. They support interactive geometric analysis and do not establish relaxed structures,
elastic equilibria or global optimality.

## 10. Two different grains (FCC/BCC and other interfaces)

Implementation: `Bicrystal`, `bicrystal`, `misorientation_range`, `angle_presets` and
`axial_displacement` in [crystal.py](../../src/dichromatic_map/crystal.py);
`projected_coincidence_sites`, `projected_near_pairs` and `_exact_common_cell` in
[matching.py](../../src/dichromatic_map/matching.py).

`Bicrystal` stores each grain's lattice and reduced axis key and the ratio
`s = a₀(G2)/a₀(G1)`. Analysis lengths stay in G1's a₀. Both axes lie along the common
analysis z, and each grain keeps the frame of its own axis (Section 2), so `θ = 0`
aligns the x axes of the two frames. Grain 2's unstrained positions are

```text
x(n,l) = s R(-theta/2) (P2 n + o2_l),        current = F x + t,
```

that is, `projected_columns(..., scale=s)` multiplies the rotation before F and t.
Reference half-indices remain in each grain's own a₀/2. Only identical lattices,
axes and lattice constants (`s = 1` exactly) form a *homophase* bicrystal, which
uses every algorithm of Sections 2–9 unchanged. All other combinations follow the
rules below. The public functions accept one value or one value per grain for
`lattice` and `axis`, plus `scale`.

### Layers and angle range

Each grain keeps its own layer count, spacing and axial repeat (both scaled by its
a₀). Layer IDs of different grains are unrelated, and the two axial periods are in
general incommensurate. Layer symbols and sizes are indexed by layer ID up to the
larger count; visibility filters remain per grain.

Rotating grain g by its own axial symmetry adds multiples of `360°/n_g` to θ, so θ
is periodic with `P = 360°/lcm(n1, n2)`. Grain exchange is not a symmetry. A
half-turn about an in-plane line maps θ to `-θ + 2(α2 − α1)`, where `α_g` are the
analysis-frame angles of grain g's cubic two-fold axes normal to its axis. If some
offset is a multiple of P, the input interval is `[0, P/2]`; otherwise all of
`[0, P]` is kept. FCC[110]/BCC[111] therefore uses 0–30°, FCC[110]/BCC[001] 0–45°,
and a pair of `[1 2 3]`-type axes without such a two-fold axis 0–360°.
`AngleRange.sign_equivalent` records whether θ and −θ are equivalent.

### Orientation-relationship presets

For FCC/BCC pairs the preset menu lists orientation relationships instead of Σ:

| Name | Parallel planes | Parallel directions |
| --- | --- | --- |
| Bain | (001)γ ∥ (001)α | [100]γ ∥ [110]α |
| Nishiyama–Wassermann (NW) | (111)γ ∥ (011)α | [1 1 −2]γ ∥ [0 −1 1]α |
| Kurdjumov–Sachs (KS) | (111)γ ∥ (011)α | [−1 0 1]γ ∥ [−1 −1 1]α |

Each relationship defines a rotation G from BCC to FCC cubic components, built
from orthonormal triads (plane normal, direction, their cross product). A grain-g
cubic vector maps to analysis coordinates by `R(φ_g) C_gᵀ`, so a symmetry variant
`S1 G S2` (24 × 24 proper cubic rotations) applies to the chosen axes only if it
maps `d̂2` to `d̂1`; then `C1ᵀ S1 G S2 C2 = R(−θ)`. Each such θ is reduced into the
interval above and duplicates within 1e-7° are removed. FCC[110]/BCC[001] gives
Bain at 0° and NW at 9.74°; FCC[110]/BCC[111] gives KS at 24.74°; FCC[111]/BCC[110]
gives KS at 24.74° and NW at 30°. Other combinations have no presets, and the
default angle is then the first preset or 0°.

### Exact common cell and selected-cell fitting

The quaternion construction of Section 4 assumes one lattice. For two different
grains `_exact_common_cell` recognizes every entry of `B2⁻¹ B1` as a rational with
denominator at most `max_denominator` within `1e-9 max(1, |entry|)`, giving
`B2⁻¹ B1 = P/d`. The same congruence kernel and Gauss reduction yield M1 and M2,
accepted only if `B1 M1 = B2 M2` to 1e-8 a₀. Angles up to 360° are accepted. A
lattice-constant ratio entered as rounded decimals is generally incommensurate, so
usually no exact cell exists; for example FCC/FCC [001] with `s = 0.8` gives the
4 × 4 / 5 × 5 cell. The selected-cell fit (Section 7) uses the scaled bases
directly. `StrainedCell.atoms` multiplies each
grain's determinant by its own layer count, and the readouts list each grain's
axial repeat instead of a common C3.

### Projected-column matching

Exact and local matching compare every G1 column with every G2 column, regardless
of layer, using the binned algorithms of Sections 4 and 5 on the complete arrays.
Results are grouped by G1 layer and carry the G2 layer of each match
(`coincident_second_layers`, `LocalPairs.second_layers`). This is a coincidence in
projection, not a three-dimensional coincidence site. An overlay requires both
endpoint layers to be visible in their own grains. Mutual-nearest matching runs as
one job, because the nearest G1 column of a G2 column may belong to any layer.
For a homophase bicrystal both layer fields are equal.

### Cells, counts and vectors

A manual cell's vertices share one (G1 layer, G2 layer) pair; `CellVertex.second_layer`
stores the G2 layer. Counting, selected-cell fitting and completion take one layer
per grain and subtract each grain's own layer offset. Completion considers only
operations certified in both lattices: G1's axis-preserving operations, each
verified in G2. Grain exchange is not offered.

Each atom's z is its own grain's layer height `s_g (h/2)·ẑ_g`; P2's axial image uses
the repeat of P2's grain. Vectors within one grain, or in a homophase bicrystal,
still difference integer indices first. A grain's crystal components and lattice
coordinates use that grain's own lattice constant.

## Appearance state and marker rendering

`PatternState.grain_colors` stores two `#RRGGBB` strings; `layer_symbols` stores
one unique marker identifier per axial layer, shared by both grains. The Qt-free
`appearance.py` validates the color format and normalizes it to lowercase. It
checks symbol count, membership and uniqueness, while allowing the two grain
colors to match. The original twelve PyQtGraph symbols remain the defaults for
the first twelve layers; later layers use `number:13` through `number:256`.
All numbered identifiers from `number:1` through `number:256` are valid regardless
of the current layer count, so an assigned numbered symbol survives a geometry
change to fewer layers. Resizing preserves valid retained assignments and fills
new layers from unused defaults.

`PatternState.layer_size_scales` stores one diameter multiplier per axial layer,
shared by both grains. Each value must be finite and within `[0.25, 4.0]`;
`1.0` preserves the original size. Geometry changes retain scales for surviving
layer indices and initialize new layers to `1.0`. This preference belongs to the
layer, so changing its symbol does not reset its size.

`ui/markers.py` resolves ordinary identifiers to built-in symbols and numbered
identifiers to cached `QPainterPath` circles with numeral cutouts. It does not
modify PyQtGraph's global symbol registry. The numerals use built-in seven-segment
vector outlines rather than system fonts, so headless Qt environments cannot
replace distinct numbers with identical missing-glyph boxes. Plot markers and control icons share
this resolver. Grain colors also feed the reference axes, manual-cell outlines
and legend; G1 keeps a filled style with a darker edge and G2 keeps an outline.

Rendering multiplies the existing zoom-dependent marker diameter by the layer's
size scale, then applies the existing grain, alternating-layer and coincidence
factors. Local-pair markers also use their layer's scale. The multiplier changes
display diameters, not atom coordinates, crystallographic lengths or numerical
matching thresholds. A scale of `1.0` reproduces the existing zoom response and
relative G1/G2 sizes. PNG export preserves these marker styles.
Legend samples cap large symbols to keep them inside their boxes and clear of
neighboring labels; this does not change the plotted sizes.

The `APPEARANCE` controls expose size scales as percentages from 25% to 400%,
disable symbols assigned to other layers and reject
duplicate assignments in callbacks. Appearance updates repaint existing data and
refresh affected icons and overlays. They do not invalidate physical geometry,
matching or count results, schedule numerical work, or clear selections, strain
or translations. `Reset appearance` restores these style preferences, including
all size scales to `1.0`.

## PNG and SVG rendering

`PatternPlot.save(path)` exports the normal annotated `PlotItem` at a width of
1800 pixels. `save(path, clean=True)` builds an unshown `GraphicsView` and
`ViewBox` containing copies of the currently visible G1/G2 scatter data and
styles. It copies the live view range and pixel dimensions, retaining
rotation, visibility filters, colors, symbols and sizes. The export scene has no
title, axes, grid, border or annotation items, so reference axes, legends, readouts,
CSL/local-pair overlays, cells, GB lines and vectors are absent. Clean PNG uses
an explicit pure-white background by default; `transparent=True` selects a
zero-alpha background in both the temporary view and the image exporter.

`PatternPlot.save_svg(path, transparent=False)` writes only visible atom paths
through Qt's SVG paint engine, including the paths used by numbered symbols.
It maps the current atom positions and marker sizes into the exported viewport
and adds an SVG clip path for symbols crossing its edges. The file contains
vector geometry rather than embedded scatter pixmaps. Its optional white
background follows the same choice as clean PNG.
Atom positions use the same aspect-preserving scale as PNG after rounding the
output height to whole pixels; pixel-sized markers retain the exporter's
width-based resolution scale. Keeping these scales distinct avoids position
drift at fractional viewport sizes.

In the browser, transparent clean PNG starts with an unfilled Canvas. SVG
records the existing Canvas marker geometry as circles and paths, with vector
text for numbered markers. Both exports use the current visible-atom data and
wait for the exact render result; SVG clips atoms to the same plot rectangle.

The separate scene leaves live item visibility, view geometry and physical state
untouched, and its temporary resources are released even if export fails. The
`Clean PNG (atoms only)` checkbox is initially unchecked and the shared
`White background (atoms only)` checkbox is initially checked. Neither export
preference is part of the session schema. SVG always contains atoms only.

## Boundary planes and one-dimensional recurrence

`boundary_options` and `index_boundary` in `boundary.py` use the guide map
T = F R(±θ/2) P, where P projects cubic indices into each grain's zone frame.
A primitive normal h must obey h·z = 0 for zone axis z. Its trace follows
T(z × h). The measured GB normal n pulls back to Tᵀn, normalized in the
reference crystal. Deviations are measured between lines in the analysis
plane. For a primitive layer basis A in a/2 units, set (p, q) = hᵀA.
The shortest trace step has coefficients (q, −p)/gcd(p, q), respecting centering.

For undeformed grains each family pair also returns an `alignment` with the
target angle and common unit vector. Let δ be the signed trace angle from G1
to G2. Changing θ by Δθ turns G1 by +Δθ/2 and G2 by −Δθ/2, leaving a gap of
δ − Δθ modulo 180°. Choose the closest allowed θ′ = θ + δ + 180° k for integer k.
The common trace follows G1 rotated by (θ′ − θ)/2. An odd k gives the other
bisector. Folding a solution by point-group symmetry can change the requested
Miller indices, so the solver reports an unavailable target if no such k exists.
For general F, rotations and deformation need not commute. The rigid action
therefore requires the original unstrained lattices.

`recurrence` in `recurrence.py` searches along the actual GB. For a reduced
basis u, v, take R = max(‖u+v‖, ‖u−v‖)/2. Enumerate the strip −R ≤ s ≤ Lmax+R,
|q| ≤ R. Subtracting L² from the squared distances leaves lines −2sL+s²+q².
Form each lower envelope, merge breakpoints and minimize the larger quadratic
on each interval. Check shared corners and exclude a truncated descending
tail. Detection is independent of plot sampling. Over 100000 strip sites in
one grain or 24000 merged intervals, the viewer requests a shorter scan.
Schema 8 saves `gb_max_length` and `gb_tolerance` (defaults 150 and 0.1).
Results are recomputed on demand.

### Automatic symmetry cells from a GB return

`symmetry_cells.py` validates the selected minimum against the current geometry
with `read_motif` and uses the manual completion routine's `_symmetry_steps`.
Let Bᵢ be the oriented, undeformed layer bases, π preserve or exchange the grains,
and Q₀ be the reference operation in the plane. Both Mᵢ = Bᵢ⁻¹ Q₀ Bπ(i) must
be integer matrices with determinant ±1. With deformation gradients Fᵢ,
a single orthogonal Q must satisfy Q Fπ(i) = Fᵢ Q₀ in both grains.
The two coefficient columns are kᵢ and Mᵢ kπ(i), retaining the full step counts.
Their determinants must have the same nonzero sign. Their absolute values give
the half-open counts in layer zero. This checks the in-plane actions of the
crystal operations and does not prove three-dimensional periodicity.

The preview starts at each grain's layer-zero origin C1. It favors more matched
corners, then fewer total layer sites, then the smaller maximum C1-to-C3 distance.
It retains opposite placements separately. The pairing test checks a 3×3 stencil
around rounded coordinates in a Gauss-reduced basis for each competing axial
coset, restricted to the same layer for identical grains. Previewing never
invokes the strain fitter. Explicit acceptance passes both sets of original
coordinates to the manual cell workflow.

## Equal axial shifts in the experimental analysis

For each grain, `secondary.py` uses the plane spanned by the selected translation
and the axis. In units of the shortest fixed-height row step H and full axial
period Z, the surface translations are generated by (1, 0) and (α, 1/J).
For each layer offset O within one axial repeat, solve (hᵀA)k = −hᵀO, where
h is the plane normal and A is the layer basis. An integer solution exists if
the gcd of the two coefficients divides the right-hand side. The first positive
height gives Z/J and the coordinate along H modulo 1 gives α. Subtracting
multiples of this solution reduces any surface translation to a fixed-height
translation, hence an integer multiple of H.

Take the smallest positive integers R₁, R₂ satisfying R₁Z₁/J₁ = R₂Z₂/J₂ and
set aᵢ = Rᵢαᵢ mod 1. In a coprime m∶n reference the row steps project to λ/m
and λ/n. In units of λ/(mn), fixed-height differences are generated by n and
−m, spanning all integers. A shared height adds the generator n a₁ − m a₂.
If its reduced denominator is D, Bézout's identity gives a minimum positive
difference λ/(mnD) and one pair of row steps realizing it. With no positive
shared height, D = 1. The calculation takes the decimal lattice ratio as
entered. If either height count exceeds one million, the result is limited to
fixed layers with a warning. This construction concerns the selected tangential
reference only. The normal drift is reported separately.

## Session persistence and numerical export

`session.py` stores a `.dmap` ZIP archive with schema version 8. `session.json`
contains explicit physical and display inputs, not a dump of `PatternState`:
current lattice/axis/angle replace potentially stale launch parameters, arrays
become ordinary JSON lists, and selected atom indices retain their grain and
axial layer. Applied `StrainedCell` and `SelectedCellStrain` records include the
original vertices and cutoff needed to undo a selected-cell fit. Interaction
mode and partial selections are retained; rendering buffers, futures, worker
counts and local paths are excluded. Schema 2 added
`grain_colors` and `layer_symbols` to the explicit state fields; schema 3 adds
`layer_size_scales`. Schema 1 and 2 files still load with size scales of `1.0`;
schema 1 also uses the default colors and unique layer symbols. Schema 4 adds
the `symmetry` and `closure` vertex source values; schemas 1–3 still load with
their original source values. Schema 5 adds `grain_displacements`; schemas 1–4
load with empty histories. Selected atom coordinates are verified after replaying
the history. Unapplied rectangle selection is transient and saves as idle.
Schema 6 adds the `lattice2` and `axis2` parameters (null
repeats grain 1) and `lattice_ratio` = a₀(G2)/a₀(G1) (default 1), the cell `scale` with per-grain lattice/axis lists, and each
vertex's `second_layer`; schemas 1–5 load as homophase bicrystals. A homophase
vertex must use one layer in both grains. The optional schema 7 `guides` record holds visibility,
family selections, label mode and anchor. Missing guides default to off.
Schema 8 stores `guides` and the `gb_max_index` search limit. Older files default to 12.
Schema 7 drops the method selector
and automatic search bounds. Legacy applied cells retain their matrices,
but importing automatic mode leaves local matching off. Unsupported future
versions and unexpected fields are rejected.
Saved local-pair distance values are independent of the new-session default of
0.1 a₀ and load without modification.

`load_session` returns `SessionSnapshot(state, settings, view_range)`. The
loader checks schema/version, required archive members and bounded sizes,
finite numbers, array shapes, axis/layer/index validity, appearance formats and
symbol uniqueness and size-scale bounds, deformation orientation, common-cell consistency, and
selected-atom coordinates. It reads JSON directly
without extracting files or unpickling objects; CSV outputs are not inputs to
state restoration. `save_session` validates its own serialized payload and
builds the numerical tables before writing a temporary archive beside the
destination. A successful write is flushed and atomically replaces the target;
failure leaves the previous file intact and removes the temporary file.

`SessionController` checks viewport enumeration limits before replacing the
window state. It stops old timers, invalidates geometry work and drops
the previous count future's publication handle. Control signals are blocked
while applying the validated state, preventing geometry changes from clearing
imported selections. It then regenerates the plot, local pairs and manual counts
from the restored inputs. The current worker configuration is retained. View
bounds are given in display coordinates; aspect locking can enlarge a restored
view on a differently proportioned viewport while preserving its center.

`exports.build_export_tables` returns UTF-8 CSV text plus `README.txt`:

- Counts are recomputed with `count_cell_atoms` for each actual grain polygon
  and the picked layer, applying the saved GB filter only when enabled. No
  cached or viewport count is reused. Unavailable half-open values are blank.
- Vector xy components come from actual endpoint positions; the axial component
  uses reference half-indices plus the selected periodic image. The same
  physical displacement is converted to analysis/display, polar cubic and
  deformed lattice coordinates. Cross-grain vectors use both grain frames.
- Strain tables use the current per-grain deformation gradients and translations.
  SVD gives `F = R U`; `E = (F.T F - I)/2` is exported in the reference analysis
  plane and transformed to reference cubic coordinates. Rigid rotation and
  principal engineering strains remain distinct quantities.

Floating-point values use 17 significant digits. Headers and rows identify units
and frames; a₀/Å and a₀²/Å² conversions use the saved lattice constant. Incomplete
manual-cell or vector selections produce header-only tables, whereas an
unstrained grain has a real identity F and zero E. Numerical export errors fail
the save instead of silently writing partial or stale results.

`canonical_cell_basis(cell, angle)` uses exact integer extended Euclid to produce
the G1 column-Hermite form `[[a,b],[0,c]]`, `a,c>0`, `0<=b<a`. The same unimodular
column transform is applied to G2; common physical vectors are reconstructed
from the unchanged G1 F, reference basis and canonical indices. `strain.csv`
includes these indices/vectors for a current applied cell or an undeformed exact
CSL cell. UI cells, grain assignments and F are unchanged.
This canonicalizes bases of one cell, not crystal symmetry/grain-exchange classes;
cross-platform floating bit identity is deliberately not obtained by rounding.
