<p align="center"><img src="../images/dichromaticmap_logo_with_title.svg" alt="DichromaticMap project logo" width="620"></p>

# DichromaticMap user guide

[中文](../zh/README.md) · [Project home](../../README.md) · [Implementation details](development.md)

If you find DichromaticMap helpful, please cite:

> K.Q. Ding, Y.Z. Liu, Y. Zhang, L.H. Wang, X.D. Han, T. Zhu,
> “Misfit-dislocation hierarchy governs sliding of asymmetric non-CSL grain
> boundaries,” *arXiv preprint* arXiv:2609.14673 (2026).
> [https://doi.org/10.48550/arXiv.2609.14673](https://doi.org/10.48550/arXiv.2609.14673)

DichromaticMap includes a numerical Python library and an interactive viewer for
SC/FCC/BCC tilt grain-boundary dichromatic patterns. It displays two grains by
axial layer and supports exact coincidence sites, local near-pair matching,
vector measurements, atom counting, selected-cell strain fitting, PNG/SVG export and restorable sessions with numerical tables.

GUI guide: [Overview](#gui-overview) · [First session](#gui-quick-start) ·
[Crystal and orientation](#gui-orientation) · [Layers](#gui-layers) ·
[Navigation](#gui-view) · [Crystal guides](#gui-guides) · [Colors, symbols and sizes](#gui-appearance) · [GB reference](#gui-boundary) · [Experimental](#gui-experimental) · [Vectors](#gui-vector) ·
[Near-CSL](#gui-near-csl) · [Manual cells](#gui-manual-cell) · [Translation](#gui-translation) ·
[Selected-cell strain](#gui-selected-strain) · [Export](#gui-export) · [Sessions and tables](#gui-session) ·
[Troubleshooting](#gui-troubleshooting).

## Online guided tutorial

In the [online app](https://yazhuoliu.com/DichromaticMap/use.html), click
**Tutorial** beside the logo in the control panel after the pattern loads.
The guide starts only when you click it. A blue outline highlights each feature;
the bubble explains its purpose, suggests an action to try, and lists available
shortcuts. You can operate the controls and plot while the guide is open.

Use **Back** and **Next** to navigate, or the arrow keys while focused inside the
bubble. Switch between **English** and **中文** using the language selector.
Click **×**, press **Esc**, or finish the last step to close it. The guide opens
the relevant sections and tabs but does not change scientific parameters itself;
changes you make while trying the features remain. App shortcuts such as **R**
(boundary), **V** (vector), **M** (manual cell), **C** (center), **1 / 2** (boundary
sides), and **F** (all sides) work when focus is outside input fields.

The online app combines continuous angle input and reuses generated atom
data when the view stays within the buffered area.
For large views, browsers with WebGL 2 accelerate circle and diamond atom rendering;
other symbols and unsupported devices use Canvas. Picking, counts and scientific
calculations retain double-precision coordinates. The browser engine still downloads
Python and NumPy on its first start.

## Installation and launch

For a viewer without installing Python, download the archive for your OS and
architecture from [GitHub Releases](https://github.com/Yazhuo-Liu/DichromaticMap/releases).
Extract the entire archive, then open `DichromaticMap.exe` (Windows),
`DichromaticMap.app` (macOS), or `DichromaticMap` (Linux). Keep its supporting
files together. These portable builds include Python and the GUI dependencies;
see [v0.2.2 downloads](../releases/v0.2.2.md#downloads) for platform and signing details.

**macOS first launch:** The portable `.app` is not signed or notarized, so
macOS may block it. If you downloaded it from this project's GitHub Releases
and trust it, try opening `DichromaticMap.app` once. Then go to **System
Settings → Privacy & Security**, scroll to **Security**, click **Open Anyway**,
and confirm **Open**. Do not override a warning that the app is damaged or will
harm your Mac; report that issue instead. See [Apple's instructions](https://support.apple.com/en-us/102445).

The Python package requires Python 3.10 or later. Download the project and run the following from
its root directory to install the library and viewer:

```bash
python -m pip install ".[gui]"
python -m dichromatic_map
```

The numerical library requires NumPy; the viewer additionally uses PySide6 and
PyQtGraph. For numerical use only, install with `python -m pip install .`.
`dichromatic-map` is an equivalent viewer command. From the project root,
`python main.py` also launches the viewer.

```bash
python -m dichromatic_map --lattice SC --axis 100
python -m dichromatic_map --lattice BCC --axis 100
python -m dichromatic_map --axis "1 -1 3" --workers 4
python -m dichromatic_map --help
```

All plot coordinates, view dimensions and matching distances use a₀, the
reference lattice constant. A coordinate of 1 means one lattice constant.
The lattice-constant setting supplies its value in Å without changing the
normalized plot coordinates.

The three supported cubic Bravais lattices are simple cubic (`SC`), face-centered
cubic (`FCC`, the default) and body-centered cubic (`BCC`). Preset ⟨100⟩, ⟨110⟩,
⟨111⟩, ⟨112⟩ axes and custom integer axes are supported. Each geometry has its
own axial layers and repeat distance. These are point lattices with one atom
per primitive cell; additional multi-atom bases, such as diamond, are not supported.

For SC along a reduced integer axis [h k l], one axial repeat contains h²+k²+l²
layers. The repeat length is a₀√(h²+k²+l²), and the layer spacing is
a₀/√(h²+k²+l²). Thus SC [100], [110], [111] and [112] have 1, 2, 3 and 6 layers,
respectively. SC [100] shows only layer A. Matching, cell counting and strain
operations use the same layer rules for all three lattices.

### Command-line options

| Option | Meaning and default |
| --- | --- |
| `--lattice` | `FCC` (default), `BCC` or `SC` |
| `--axis` | Integer axis, default `110`; quote separated signed/multi-digit indices, e.g. `"1 -1 3"` |
| `--angle` | Reference misorientation in the selected axis range: ⟨100⟩ 0–45°, ⟨110⟩ 0–90°, ⟨111⟩ 0–60°, other cubic axes 0–180°; default Σ9 for `110`, Σ5 for `100`, lowest-Σ preset for other axes, or 0° if none exists |
| `--lattice-constant` | Reference a₀ in Å, default 3.52 |
| `--lattice2`, `--axis2`, `--lattice-ratio` | Grain 2 lattice, tilt axis and lattice-constant ratio a₀(G2)/a₀(G1); they default to grain 1's lattice and axis and a ratio of 1. Any difference selects the two-grain mode described in [Two different grains](#gui-two-grains) |
| `--width`, `--height` | Base view dimensions in a₀, default 12 and 9 |
| `--marker-size` | Atom marker size parameter, default 32 |
| `--view-scale` | Initial field-size multiplier, 0.1–5, default 1 |
| `--workers` | Background calculation concurrency limit, default up to 4, limited by available CPUs; 1 disables calculation process pools |
| `--save` | Export the initial plot to PNG and exit |

### PNG export

```bash
python -m dichromatic_map --angle 22 --save pattern.png
```

For PNG export without a display server, set `QT_QPA_PLATFORM=offscreen`. In a
shell that supports inline environment variables:

```bash
QT_QPA_PLATFORM=offscreen python -m dichromatic_map --workers 1 --save pattern.png
```

The viewer's `Export PNG…` button saves the current plot, including
display rotation and annotations. Check `Clean PNG (atoms only)` above the
button for an image containing only the visible atom symbols; see
[Saving the current plot](#gui-export).

<a id="gui-overview"></a>

## GUI overview

![DichromaticMap viewer](../images/gui-overview.png)

FCC ⟨110⟩ at the Σ9 preset, with the plot on the left and controls on the right.

The scrollable `Controls` panel is on the right. Switch the tabs at the top to
move between `ORIENTATION`, `GUIDES` and `LAYERS`. Click a section heading to expand or
collapse it. `GB / VECTOR` starts open; `VIEW / PERFORMANCE`, `NEAR-CSL` and
`MANUAL COMMON CELL` start collapsed. Scroll down to reach the status card
and export button.

| Area | Use it to |
| --- | --- |
| `ORIENTATION` | Choose FCC/BCC/SC, a viewing axis, a CSL preset or a custom angle; rotate the display |
| `GUIDES` | Show edge-on plane traces and label them by plane or direction |
| `LAYERS` | Show individual G1/G2 axial layers and the automatic common cell |
| `GB / VECTOR` | Pick a GB reference line, clip either grain to its sides, or measure a vector |
| `Experimental` | Analyze GB periodicity, local registry and dislocation geometry. Open `Translation` to move a whole grain or a selected region |
| `VIEW / PERFORMANCE` | Use `VIEW` for navigation and reference axes, `PERFORMANCE` for `CPU workers`, and `APPEARANCE` for grain colors, layer symbols and sizes |
| `NEAR-CSL` | Enable local near-pair matching |
| `MANUAL COMMON CELL` | Select four common sites, count atoms, and optionally apply selected-cell strain |
| Status card | Read the next picking instruction, visible atom/CSL counts, and calculation status |

The status card counts points in the current view. The manual-cell panel counts
the complete selected polygons, so the two totals answer different questions.

| Plot marker | Meaning |
| --- | --- |
| Filled atoms / outlined atoms | Grain 1 (G1) / Grain 2 (G2); blue / orange-red by default |
| Circle, diamond, triangle and other shapes | Axial layers; match the shape and layer name to the legend or `LAYERS` checkboxes |
| Gold markers | Same-layer exact CSL sites |
| Purple midpoint markers and short dotted links | Local near pairs and their actual atom endpoints |
| Teal dashed outline | Automatic common periodic cell, when enabled and available |
| Arrows in each grain's selected color at the lower left | Perpendicular in-plane grain reference directions, labeled `[uvw]` |
| B1–B2 and a dark line | Picked GB reference and its left/right sides |
| P1–P2 labels in their grains' colors and a purple arrow | Measured vector |
| C1–C4 and outlines in the selected grain colors | Manual-cell vertices and the separate G1/G2 polygons |

The legend follows enabled layers and overlays. It shows at most six enabled
layers; use `LAYERS` to inspect others. Every layer has a distinct symbol. The
first twelve layers retain the original default shapes; additional layers use
numbered circles. Customize them in `VIEW / PERFORMANCE → APPEARANCE`.

### Example analysis plot

<a href="../images/dichromatic_pattern_example.png"><img src="../images/dichromatic_pattern_example.png" alt="FCC ⟨110⟩ dichromatic pattern at 22 degrees, showing axial layers, coincidence sites, a selected cell, atom counts, and a cross-grain vector" width="900"></a>

FCC ⟨110⟩ at a 22° reference misorientation. The plot shows both grains'
axial layers, coincidence markers, a selected four-vertex cell with separate
G1/G2 atom counts, and a cross-grain vector after selected-cell bulk strain.
[Open the full-resolution image](../images/dichromatic_pattern_example.png).

<a id="gui-quick-start"></a>

### First session: inspect, measure and export

1. Launch `python -m dichromatic_map`. The default is FCC ⟨110⟩ at the Σ9
   preset. Wait for the status card to finish updating the atoms and CSL sites.
2. Open `LAYERS`, click `No layers`, then enable the A layer for both G1 and
   G2. This isolates one layer and its gold CSL markers.
3. Check `Automatic common cell`, then click `Fit cell` to frame the available
   periodic cell. Use the wheel to zoom further or drag to pan.
4. Click `Measure vector` (`V`), then click two distinct visible atom positions.
   Check the P1/P2 labels and vector annotation. Press `V` for a new measurement.
5. Expand `MANUAL COMMON CELL`, click `Pick 4 CSL vertices` (`M`) and select
   four gold sites in clockwise or counterclockwise order around a convex
   quadrilateral. Read G1/G2 counts in the panel and at the lower right of the
   plot. Use `Fit` to frame your selection.
6. Scroll to `Export PNG…`, choose a destination and save the image.

<a id="gui-orientation"></a>

## Setting the crystal and orientation

In `ORIENTATION`, use `CRYSTAL / AXIS` to choose `Structure` (`FCC`, `BCC` or `SC`)
and `View axis` (⟨100⟩, ⟨110⟩, ⟨111⟩ or ⟨112⟩). For another axis,
choose `Custom [h k l]`, enter three integers such as `1 -1 3`, then click
`Apply axis` or press Enter. An invalid axis displays a message below the field;
the existing geometry remains in use. Separate signed or multi-digit indices
with spaces; the all-zero axis is invalid.

Choose a `CSL preset` for an exact preset angle, or change `Misorientation`
with the number field or slider. Their range and the nearby range hint follow
the selected axis; the preset menu includes only angles within that range:

| Cubic tilt-axis family | Misorientation range | Rotation period about the axis |
| --- | --- | --- |
| ⟨100⟩ | 0–45° | 90° |
| ⟨110⟩ | 0–90° | 180° |
| ⟨111⟩ | 0–60° | 120° |
| Other axes, including ⟨112⟩ | 0–180° | 360° |

These ranges apply to SC, FCC and BCC. Custom `[h k l]` indices are reduced
and evaluated using cubic symmetry, including sign changes and permutations;
for example, `0 -2 2` uses the ⟨110⟩ range. The upper bound is half the rotation
period because exchanging the two grains identifies opposite relative rotations.
This reduction keeps the selected tilt axis fixed; it does not minimize the angle
over all cubic axis representations. If a crystal symmetry cannot be determined,
the general range is 0–180°.

The command-line `--angle` option uses the same bounds and rejects out-of-range
values instead of changing them to a symmetry-equivalent angle. The number field
shows two decimal places; the `Exact θ` readout below shows the stored angle with
more precision.
Use the preset entry to retain its exact angle. Selecting `Custom angle` alone
does not change the angle; enter the desired value. After moving the slider,
wait for CSL markers and enabled Near-CSL results before picking sites.

Changing the crystal, axis or misorientation clears GB, vector and manual-cell
selections and any applied strain. Changing the axis also selects its default
angle; changing the crystal or axis restores all layer checkboxes.

`Display rotation` ranges from −180° to +180°; use its field or slider and click
`0°` to reset it. Both grains and their overlays rotate while the screen grid
remains fixed. The reference misorientation, physical strain and grain-frame
vector components stay the same. Existing selections remain available, and
PNG export includes this rotation.

<a id="gui-two-grains"></a>

### Two different grains (FCC/BCC and other interfaces)

By default both grains share one structure, as before. Check `Set G2 separately`
to give G2 its own `G2 structure`, `G2 view axis` and `a₀(G2)/a₀(G1)`. These
controls start as a copy of G1 (ratio 1), so checking the box alone changes
nothing. Coordinates are in G1's a₀, so G2's lattice constant enters only as the
ratio, e.g. 2.87/3.59 = 0.7994 for α-Fe on γ-Fe. Both view axes point along the
screen normal, for example FCC [110] ∥ BCC [111] or FCC [110] ∥ BCC [001]. On
the command line, use `--lattice2`, `--axis2` and `--lattice-ratio`:

```bash
dichromatic-map --lattice FCC --axis 110 \
  --lattice2 BCC --axis2 111 --lattice-ratio 0.7994
```

With two different grains:

- `Orientation relationship` replaces `CSL preset` for FCC/BCC pairs. It lists the
  Bain, Nishiyama–Wassermann (NW) and Kurdjumov–Sachs (KS) relationships available
  for the chosen axes, e.g. KS at 24.74° for FCC [110] / BCC [111], or Bain at 0°
  and NW at 9.74° for FCC [110] / BCC [001]. Other combinations have no presets.
- The angle range follows both grains' axial symmetries; grain exchange no longer
  applies. FCC [110] / BCC [111] uses 0–30°.
- Each grain keeps its own axial layers (e.g. A–B for FCC [110], A–C for BCC [111]).
  Their heights are unrelated, so gold markers and near pairs show coincidences of
  *projected columns* from any G1 layer and any G2 layer, not three-dimensional
  coincidence sites. A marker is shown when both of its layers are visible.
- A manual cell uses one G1 layer and one G2 layer for all four vertices; counts
  report each grain in its own layer.
- Exact periodicity requires commensurate in-plane lattices. To explore local
  registry with measured lattice constants, use Near-CSL. To impose a common
  cell, select four compatible pairs and explicitly apply a selected-cell fit.
- Vector readouts give G2 components in G2's own lattice constant, `a₀(G2)`.

Uncheck the box to return to one structure for both grains. The `Lattice
constant a₀` field in Å still converts exported lengths, as before.

<a id="gui-layers"></a>

## Choosing visible layers and the automatic cell

Open `LAYERS`. The information above the checkboxes gives the number of axial
layers, their spacing and the axial repeat. Hover over a grain/layer checkbox
to see its height in a₀.

- `All layers` enables every layer in both grains; `No layers` clears them all.
- Each `G1` and `G2` layer checkbox acts independently. To isolate one layer,
  click `No layers`, then enable that layer in both grain columns.
- Gold CSL and purple near-pair markers require that layer in both grains.
  Hiding one grain's layer also hides its matching overlay.
- Hidden atoms cannot be picked. A selected manual cell keeps its counted
  layer regardless of later display-layer changes.

`Automatic common cell` is off initially. Enable it to show the available
exact or strained periodic cell, then use the adjacent `Fit cell` to bring
that cell into view. The checkbox controls only the outline.
If no common cell is available, no outline appears and
`Fit cell` is unavailable. This cell is distinct from a manually picked region.

<a id="gui-view"></a>

## Navigating the plot

Drag with the left mouse button to pan; use the wheel to zoom. A drag moves
the view even during picking, while a left click selects a point. Pan, zoom
and clicks on empty space preserve unfinished selections. Read the status
card if a click is rejected.

Expand `VIEW / PERFORMANCE` and open `VIEW`. `Field size` sets the visible span
relative to the launch dimensions (12 × 9 a₀ by default). Larger multipliers
show more atoms; smaller ones magnify a smaller region. Use the slider or
`0.1×`, `0.5×`, `1×`, `2×`, `3×`, `5×` buttons. `Center view` (`C`) centers the
current field on the origin while keeping its scale. Use `Fit cell` in `LAYERS`
for an automatic cell or `Fit` in `MANUAL COMMON CELL` for a selected polygon.

`Grain reference axes` is checked by default in `VIEW`. It shows two perpendicular
in-plane reference directions for each grain in its selected color (blue for G1
and orange for G2 by default), with crystal direction labels `[uvw]`. For a [110]
viewing axis, the labels are
`[-1 1 0]` and `[0 0 1]`. All four arrows share one fixed origin at the lower left
of the viewport. Color distinguishes the grains, without G1/G2 headings.
The origin and panel size stay fixed as the arrows rotate, and panning or zooming
preserves their screen size and placement. They indicate orientation, not atom
positions or vector lengths. Uncheck the option to hide them and free that area.

The arrows follow each grain's reference rotation (± half the misorientation)
and `Display rotation`. With strain applied, they also follow the grain's polar
rigid rotation and remain perpendicular. They are an orthogonal reference frame,
not the actual sheared or stretched lattice vectors. Vector measurements report
actual displacements; their readout is placed above the axes while the overlay
is visible. Normal PNG export includes the axes when enabled; clean export omits them.

In `PERFORMANCE`, `CPU workers` sets the background concurrency limit and changing it
refreshes calculations. Angle previews use threads. Heavier
multilayer matching chooses an executor according to workload. Angle previews retain
only the newest pending view.
Choose 1 if process creation is restricted. Navigation
remains available during calculation. After a geometry change, wait for new
atom positions before picking.

<a id="gui-guides"></a>

## Crystal guides

1. Open the `GUIDES` tab between `ORIENTATION` and `LAYERS`.
   Turn on `Show guides` (off by default).
2. Select {100}, {110}, {111} or {112} independently for each grain. Only
   planes containing that grain's viewing axis have edge-on traces. Unavailable
   families are disabled. Both grains initially select {100} and {111}.
   For a [111] view, try {110} or {112} instead.
3. Each distinct trace appears once per grain, in the grain's color.
   Switch `Plane (hkl)` to `Direction [uvw]` for the direct trace direction.
   Along [110], (001) gives [1 −1 0] and (1 −1 1) gives [1 −1 −2].
4. The lines pass through the origin. Use `Pick point` to snap to a visible
   atom or click an empty location. `Esc` cancels picking and `Origin` resets
   the point. The anchor stays fixed in analysis coordinates even when atoms move.
5. In `Align`, select a trace by grain, plane and direction, then choose
   `Horizontal` or `Vertical`. A boundary defined with `Pick GB` is also available
   as `GB` even with guides off. The shortest turn changes only the display
   rotation, preserving the physical view center, misorientation and strain.

Guides show orientations. A line through an arbitrary point need not coincide
with an occupied plane. The lines follow the full uniform deformation, including
shear. Local translations do not change their directions. Sessions save the
guide options and anchor. Normal PNGs include visible guides. Atoms-only
PNG and SVG exports omit them.

<a id="gui-appearance"></a>

## Choosing grain colors, layer symbols and sizes

Expand `VIEW / PERFORMANCE` and open its third tab, `APPEARANCE`.

The plot background is pure white (`#FFFFFF`); the grid keeps its existing colors.

1. Click the G1 or G2 color button to open the color dialog. Choose a color and
   confirm; cancelling keeps the previous color. Each grain's atoms, reference
   arrows, manual-cell outlines, layer icons and legend update together.
   G1 retains filled markers and G2 retains outlined markers.
2. Use the symbol menu beside a layer to choose its marker. The selected symbol
   applies to that layer in both grains, including its CSL and local-pair markers.
   Other layers must use different symbols: choices already assigned elsewhere
   are disabled. Change the other layer first to free a symbol for reuse.
3. Set each layer's `Size` to a percentage from **25% to 400%**. The default,
   **100%**, preserves the original appearance; 50% halves the marker diameter
   and 200% doubles it. The setting applies to that layer in both grains and
   its CSL and local-pair markers. G1/G2 styling and the usual response to zoom
   are preserved. Each layer's size is independent of the other layers.
4. Click `Reset appearance` to restore the blue/orange grain colors, the
   original sequence of twelve shapes, and every size to 100%. Additional layers receive numbered
   circles, keeping all layer symbols distinct. Numbered circles are also
   available as explicit choices.

Appearance changes update the drawing without restarting calculations or clearing
picked points, counts, strain or translations. PNG export uses the selected styles.
Changing the lattice or view axis keeps the grain colors, symbol assignments
and sizes for retained layer indices; new layers receive unused default symbols
and a size of 100%. `Save session…`
saves these choices, and `Import session…` restores them. Older session files open
with a size of 100% if they have no saved sizes; files without saved colors and
symbols also use the defaults for those settings.

<a id="gui-boundary"></a>

## Defining a grain-boundary reference

### Pick two points

1. In `GB / VECTOR`, click `Pick GB` (`R`). Click a visible atom for B1, then
   another at a distinct projected position for B2. Either grain is eligible.
2. The dark reference line appears, and the GB-side controls become visible.
   Left and right are relative to the directed line B1→B2, not screen left/right.
3. Use `G1 · Left`, `G1 · Right`, `G2 · Left`, `G2 · Right` independently, or
   choose `G1:L / G2:R` (`1`) or `G1:R / G2:L` (`2`) for opposite half-patterns.
4. Use `Show all sides` (`F`) to restore both sides. Layer checkboxes still
   apply. To replace the reference, press `R` and select two new atoms.

The line controls display-side clipping; it does not alter atom positions.
To remove it, press `R` to clear the old line, then `Esc` to leave picking mode.
Manual-cell counts use both sides unless `Apply GB side visibility to counts`
is checked in that panel.

### Construct a line from planes or inclination

Open `GB planes` and choose a mode, then click `Preview`. Preview leaves both
crystals and the active GB unchanged.

- `From plane` takes a signed plane, e.g. `1 -1 1`, containing the selected grain's view axis.
- `Inclination` takes a counterclockwise angle in degrees from analysis x, independent of display rotation.
- `Two families` takes one cubic family per grain, e.g. `111` and `331`. Separate
  multi-digit indices with spaces. All in-zone pairs appear in order of absolute
  gap after opposite normals are merged. The signed gap runs from G1 to G2
  modulo 180°. Select a pair and set `GB follows` to the bisector (default),
  the G1 trace or the G2 trace. Perpendicular traces give two bisectors.

`Apply GB` places the line at B1 or the origin. B2 marks the direction and can
fall between atoms. FCC [110] at 22° gives four pairs for `{111}` and `{331}`.
The closest, (1 −1 1) and (3 −3 1), differ by +0.001713674°. Their bisector
has φ = 65.73646715°. The grain misorientation remains 22°.

To align the selected traces, check **Target θ** and click **Align pair + apply GB**.
For the pair above, θ becomes **22.00171367°**. Each grain rotates rigidly by
about 0.00085684° in opposite directions. The shared GB passes through B1 or
the origin. Both viewers use the unrounded angle without snapping to a nearby
CSL preset. The same-layer steps still measure √6/2 and √38/2, so coincident
traces alone do not establish a common repeat.

If the signed pair has no solution in the allowed range, choose another pair
or use **Apply GB** at the current angle. Restore any translations or strain
before changing θ. An angle change clears previous atom picks, manual cell
selections and analysis results, retains B1 and reindexes the GB.

### Read the two plane assignments

For each grain the viewer pulls the actual GB normal back to the reference
crystal, normalizes it and finds primitive indices within the maximum absolute
index (default 12, range 1–48). `G1 trace` and `G2 trace` overlay the three
closest candidates and the best alternatives at lower bounds. Signed deviations
run from each candidate to the actual GB. A nonzero deviation indicates an
approximation. `Trace repeat` measures the shortest same-layer Bravais
translation along that candidate in G1 a₀. A common period along the actual
GB requires a separate test. Sessions retain B1, B2 and the index limit.
Plane assignments are recomputed on load.

<a id="gui-experimental"></a>

### Experimental

Define a GB for analyses A, B, C1 and C2. All lengths use G1 a₀, with t along B1→B2
and n pointing left. These analyses leave the lattice, positions and deformation
unchanged. Results clear on input changes and can be exported as CSV. The separate
[Translation](#gui-translation) control moves atoms and saves the moves in the session.

Clear **Show experimental overlays** at the top of **Experimental** to hide
repeat vectors, symmetry cell previews, local registry marks, plane traces and
crossings, the translation selection and the λ/Λ markers on E(L). Check it again
to restore the overlays enabled in each panel. The GB, crystal guides, accepted
manual cell and E(L) curve stay visible. Toggling keeps results and selections
and leaves all applied translations in place.

#### A · GB periodicity

Open `Experimental` → `A · GB periodicity`. Set `Max length` (default 150, range
1–1000) and `Tolerance` (default 0.1, range 0–0.5), then click `Analyze`.
All lengths use G1 a₀. The scan follows the actual B1→B2 direction even when
no low-index plane fits. Each translation has zero axial displacement in
its own grain. Different lattices or axes need no shared axial period.

Let **t** be the unit tangent and **n** the left unit normal. For each distance
L, find the Bravais translation **v** closest to L**t** in each grain. Call the
two distances d₁ and d₂. The list shows local minima of E(L) = max(d₁, d₂)
within tolerance in increasing length, excluding zero translations. An empty
list applies only to the specified range and tolerance. Zero tolerance allows
floating-point roundoff. Small residuals alone cannot establish an exact CSL
or a two-dimensional interface period.

- The list starts with **G1 ∶ G2** step counts m ∶ n. Each count is the gcd of
  the two integer coordinates k in that grain's primitive layer basis. Multiples
  such as 2 ∶ 5 and 4 ∶ 10 stay distinct. Select a return to see the reference
  directions and actual translations **v** in analysis coordinates.
  With s = **v**·**t** and q = **v**·**n**, the differences are Δt = s₁ − s₂ and
  Δn = q₁ − q₂. The projected primitive row steps p₁ = s₁/m and p₂ = s₂/n
  measure distances along the GB. Interplanar spacing dₕₖₗ measures distance
  along a plane normal. Even when m p₁/(n p₂) = 1, check the normal mismatch.
  Relative misfit f = 2Δt/(s₁ + s₂) appears as a percentage and as a fraction
  in CSV. The list displays E ≈ 0 within roundoff. Details and CSV retain the
  measured errors. CSV includes `m,n,p1,p2,ratio,separation`, with the last
  two fields giving the span ratio and |**v**₁ − **v**₂|.
- `Show vectors` overlays both translations and L**t** from B1. `Fit view` changes
  the view. `Matches CSV` saves the accepted returns. The analysis preserves
  uniform deformations and atomic positions. Rigid shifts cancel. Rectangular
  shifts break translation symmetry and disable the scan.

The plot shows d₁(L), d₂(L) and E(L), with a dashed tolerance line. Click
a marked minimum or select it in the list to inspect its vectors. `Focus`
zooms in on that return. `Overview` restores the entire interval. `Curve CSV`
exports `length,d1,d2,error` over the full scan even when no returns qualify.
Samples are spaced more closely near breakpoints and curved segments. The
piecewise distance functions determine the minima independently of zoom.

The 22° bisector above has 14 returns at the default limits. The first
compares 5 × a₁/2 [−1 1 2] with 2 × a₂/2 [−1 1 6], giving L ≈ 6.14406918,
E ≈ 0.02034503 and f ≈ −0.66226%. The two candidate traces have same-layer
steps √6/2 and √38/2. Their irrational ratio √(19/3) would preclude an exact
finite common translation along those traces even if made strictly parallel.

##### Automatic symmetry completion of the selected edge

When the scan finishes or you select a return in the list or on E(L), the viewer
uses its two actual translations as the first edge and checks shared crystal
symmetries for an independent second edge. `Show symmetry cell` starts on.
G1 has a solid outline and G2 a dashed one. Switch placements in `Second edge`.
`Fit cell` frames the outlines. If no symmetry qualifies, you can still pick
three vertices manually and complete the parallelogram.

Reverse the families above and use the bisector of G1 (3 −3 −1) and G2 (1 −1 −1).
The first return is 2 ∶ 5. Reflection across the analysis x axis with grain
exchange gives second edges 5 × a₁/2 [−1 1 2] in G1 and 2 × a₂/2 [−1 1 6] in G2.
Reflection across y reverses these edges. Both placements have 40 atoms per
grain in layer zero under half-open counting. The first edge ends at a pair
separated by about 0.04069006 a₀.

- B1 and B2 set the analysis direction and may lie between atoms. The preview
  starts at the two layer-zero origins, including any rigid shifts. For an initial
  offset δ₀ at C1, the C2 offset is δ₀ + **v**₁ − **v**₂. The readout lists all
  four pair distances. Grains with different structures or axes use projected columns.
- `Use cell` copies both sets of actual vertices into an empty manual selection
  on the original, unmoved lattices and starts counting. C1 and C2 must coincide
  or be unique mutual nearest neighbors within `Local pair distance`. Generated
  corners C3 and C4 outside the pairing test are flagged. You can then enable
  Near-CSL for optional manual strain fitting.
- Previewing leaves the lattice intact. A candidate need not be an exact common
  cell. Other second edges remain available manually. For instance, a₁/2 [−8 8 2]
  in G1 and a₂/2 [−7 7 6] in G2 yield 50 atoms per grain without this symmetry.

#### B · Local registry

Set the start from B1, length, half-width, distance cutoff and axial layer. Defaults cover
0–30, with half-width 1 and cutoff 0.5. Both endpoints must lie in the closed strip at
the same physical axial height. The two full lattices are independent of the viewport,
hidden layers and side clipping. If axial periods differ, only common heights in the
first repeat of each grain starting at z = 0 are compared. This is geometric registry.
It does not identify bonds or relaxed dislocation cores.

- Mutual nearest keeps reciprocal nearest neighbors including exact matches and ties.
- Directed searches from each G1 site to G2, allowing reuse of a G2 site.
- Ordered aligns sites along each trace row, then aligns rows without crossings in each
  height. A pair costs its squared distance, a single gap half the squared cutoff.
  The viewer reports ambiguity and displays one optimal solution.

Optionally use the selected `GB periodicity` return to define row directions by
primitive reduction of its two integer translations. Otherwise the closest indexed
traces are used. Rigid shifts affect registry. Regional shifts are included in B
but invalidate uniform return references.

Click a data point or select a pair. The abscissa s is the tangential midpoint.
Arrows show δ = r₁ − r₂. Switch between raw components and the continued tangential
and normal components within one row pair and height. Continuation subtracts integer
multiples of the G2 row step to stay closest to the previous value. Distance is
always the raw 3D length. Ties, gaps and neighbor changes can make the branch ambiguous.
The CSV includes integer half-indices, branches, competitors and unmatched sites.
For a fixed correspondence, translating both endpoints changes δ by v₁ − v₂,
bounded in norm by 2E(L). Recheck membership and correspondence after translation.

#### C1 · Primary plane counts and closure candidates

Select a minimum in `GB periodicity`, enter a family and click `Analyze`.
The anchor grain's selected translation and axis span the reference plane for the
decompositions. Display one stack or all members with levels and crossing markers.
Homophase closure remains available if the family has no member in the zone.

- Signed counts use the actual Bravais translation of each grain. For a primitive
  normal h the number of occupied intervals is N = r h·V/a. Use r = 1 for SC,
  FCC with all indices odd or BCC with even index sum. Otherwise use r = 2.
- The overlay follows the actual shifts and deformations within 1 a₀ of the GB.
  Count isolated intersections in (0,L]. Pair ordered hits across the GB
  by minimum squared separation. Diamonds mark surplus hits under one such assignment.
  They depend on the translation state and segment endpoints.
- For identical lattices, axes and constants, identify like cubic axes in a common
  material frame. Use the G2 − G1 circuit convention. The discrete closure is V₂ − V₁.
  The Frank–Bilby content is (F₂⁻¹ − F₁⁻¹)Lt, where F includes orientation and
  uniform deformation. These differ because the two translations can miss Lt.
  With distinct reference crystals, report independent counts only.
- Enumerate minimum-count sums of shortest perfect Bravais vectors. For FCC also
  consider splitting mixed vectors into a pure edge vector and one lying in the
  anchor plane. At most 256 solutions are shown with explicit truncation.
  These are hypotheses without core identification or energy ranking.

The first 5∶2 return at 22° gives net advances +4 and +2 for (1 −1 1) and
(1 −1 −1). The closure a₀/2 [3 −3 2] requires at least four perfect vectors.
Anchoring G1 permits a split into 4 × a₀/2 [1 −1 0], a₀/2 [0 1 1] and
a₀/2 [−1 0 1]. Other decompositions have the same closure.

#### C2 · Secondary phase and spacing

Select a `GB periodicity` return, anchor grain, axial condition and initial phase at B1
(default zero cycles). The anchor defines a hypothetical metric without changing either
lattice. Initial phase is assumed independently of rigid shifts. Optional markers on
E(L) indicate λ and multiples of Λ, not locations of observed cores.

- Reduce the step counts to coprime m and n, dividing the measured tangential spans by
  the same factor to give L₁ and L₂. The anchor span is λ. For oblique traces the
  model uses tangential projections and reports normal drift separately.
- `Fixed layers` gives a minimum relative step b = λ/(mn). `Equal axial shifts`
  (default in C2) also allows both grains to shift by the same physical axial height.
  The surface translation groups determine the smallest permitted b. This does not
  relax the layer constraints of A or B. The readout indicates when only the
  fixed-layer subgroup is available.
- In cycles, Φ(s) = Φ₀ + s(λ/b)(1/L₁ − 1/L₂). Inspect the drift bΦ and its wrapped
  value in [−b/2,b/2) by clicking or moving the slider. Λ is the reciprocal absolute
  phase slope. Equal spans have no finite tangential beat. A wrap only changes branch.
- At 22° in FCC [110] use the 5∶2 return with G1 anchored. Then λ ≈ 6.123724 a₀.
  A simultaneous shift of half an axial repeat allows 3/2 and 1/2 row steps.
  Their reference difference is λ/20, corresponding to a₀/8 [−1 1 2] before projection.
  This gives Λ ≈ 46.386705 a₀ (16.33 nm at 3.52 Å). Fixing both layers doubles b and Λ.
  The 10∶4 return reduces to the same reference. Selecting 78∶31 changes the model.

The estimate assumes the selected step accommodates the residual tangential mismatch.
It cannot establish a 3D DSC lattice, elastic accommodation or actual defect spacing.
Check termination, steps and relaxation independently. The CSV includes counts, projected
spans, initial phase, step choices, frequency, predicted spacing and the full profile.

### Keyboard shortcuts

| Action | Effect |
| --- | --- |
| Drag / mouse wheel | Pan / zoom while retaining an unfinished selection |
| `R` | Clear the old GB reference and start picking B1/B2 |
| `V` | Clear the old vector and start picking P1/P2 |
| `M` | Start/resume manual picking, or pause it when active; starts a new cell if four vertices were complete |
| `C` | Center the view at its current scale |
| `F` | Show both GB sides of both grains; layer visibility still applies |
| `1` / `2` | Show G1 left/G2 right, or G1 right/G2 left |
| `Esc` | Return to idle mode while retaining selected points |

<a id="gui-vector"></a>

## Measuring vectors

In `GB / VECTOR`, click `Measure vector` (`V`), then click a visible atom for
P1 and a second atom at a distinct projected position for P2. Labels identify
the chosen grain and layer. You can pan or zoom between picks. The arrow and
a readout at the lower left of the plot appear after P2; the readout sits above
the grain reference axes when they are visible. The arrow represents P1→P2. A same-grain selection reports that grain's coordinates; a cross-grain selection reports both G1 and
G2 representations of the same physical displacement.

If atoms overlap, use `LAYERS` to hide the unwanted grain or layer before each
pick. At an exact G1/G2 picking tie, G1 is selected first; check the P1/P2 labels.
To replace a measurement, press `V` and pick again. To clear it without starting
another, press `V`, then `Esc`. `Esc` alone leaves the existing points in place.

| Readout | Meaning |
| --- | --- |
| `G1/G2 current (polar)` | Actual displacement in the grain's orthonormal cubic frame, following its rigid rotation; includes strain-induced length and direction changes |
| `G1/G2 lattice [uvw]` | When strain is present, coefficients in the grain's deformed conventional lattice basis; these may stay unchanged for the same atom pair within a grain |
| `· full` / `· in-plane` | When P1 and P2 differ in height, each line above splits into the complete 3D vector and its in-plane component `(Δx, Δy, 0)`, in the same frame and units |
| `Current \|Δr\|/a₀` | Current three-dimensional vector length; with different heights, also the in-plane length `\|Δxy\|/a₀` and the axial component `Δz/a₀` |
| `View Δxy/a₀` | For cross-grain measurements, components in the displayed projection |

Lines that describe one grain, and the P1/P2 labels, use that grain's current
color; changing a color in `APPEARANCE` recolors an existing measurement.
Endpoints on one layer with axial image 0 show a single representation per
grain. Different layers, or a nonzero `P2 axial periodic image`, give the
vector an axial component, so the full vector and its in-plane component are
listed separately, including their `[uvw]` forms.

The `current` components and physical lengths are normalized by the reference
a₀; `lattice [uvw]` entries are dimensionless coefficients in the deformed
conventional lattice basis. `[uvw]` denotes a direct-lattice direction, not
reciprocal-plane indices `(hkl)`. Simple components retain forms such as
`a₀/2[1 1 2]`; general directions use real-valued `≈ a₀[...]` components.

The displacement includes deformation, rotation, relative translation and
axial layer-height differences. `P2 axial periodic image` appears in
`GB / VECTOR` while vector picking is active or points are selected. It chooses
P2's axial periodic image from −4 to +4 (default 0), changing the represented
3D vector without adding thickness or replicating the plotted lattice. The
arrow shows only its 2D projection. Panning and display rotation preserve the
grain-frame readouts; displayed cross-grain x/y components follow rotation.

<a id="gui-near-csl"></a>

## Using Near-CSL

1. Open `NEAR-CSL` and click `Enable Near-CSL`. Matching is off initially.
2. Set `Local pair distance` (default 0.1 a₀; range 0.0001–0.5 a₀). Results refresh automatically
   when it changes; there is no separate Run button.
3. Enable the desired layer in both grains. Purple midpoint markers identify
   near pairs; dotted links connect their actual atoms. Read the result box
   below the controls and zoom in if links are too short to distinguish.
4. Use purple sites, optionally mixed with gold exact sites in the same layer,
   for the manual-cell workflow below. You can adjust `Local pair distance`
   while picking: existing vertices stay selected as the candidate markers refresh.
   Increase it to expose a later corner, then continue picking after the update.

The threshold is a distance in a₀. Identical crystals use same-layer pairs.
For two different crystals, distances are between projected columns regardless
of layer. Matching leaves atoms in place and does not establish a periodic cell. Gold exact sites are shown
separately from purple near pairs.

<a id="gui-manual-cell"></a>

## Selecting and counting a manual common cell

1. In `LAYERS`, isolate the same layer in both grains. Use a CSL preset for
   gold sites, or enable local matching for purple sites. Expand
   `MANUAL COMMON CELL` and click `Pick 4 CSL vertices` (`M`).
2. Pick four vertices in clockwise or counterclockwise perimeter order. Only
   gold exact CSL sites and purple local near-pair midpoints are eligible;
   ordinary atoms are not. The first vertex fixes the layer. Actual vertices
   of each grain must form a convex, non-degenerate quadrilateral without
   crossed edges.
3. The fourth vertex closes the cell. Outlines in the selected grain colors
   connect the actual G1/G2 atoms. Counts appear at the lower right of the plot and in the panel.
4. `Undo vertex` removes the last point and resumes picking; `Clear` removes
   the manual cell and its counts; `Fit` frames a completed cell. `Esc` pauses
   picking without discarding points. Press `M` to resume an incomplete cell;
   pressing it after four vertices starts a new cell.

For exact CSL sites or local near pairs in the original lattices, you can also
complete a cell from fewer picks. Exact CSL completion needs no Near-CSL mode:

- After two vertices, click `Complete by symmetry…` to preview candidates from
  the paired edge. Choose a candidate to see the two grain outlines, atoms per
  selected layer, original areas and pair distances, required principal strain,
  and polar rotations. All vertices use circles; labels with `(auto)` mark automatically completed vertices.
- After three vertices in perimeter order, click `Complete parallelogram…` to
  generate the fourth vertex separately in each grain.
- `Use candidate` completes the selection without applying strain. Candidates
  must pass the `Selected-cell strain limit` and `Rotation limit / grain` checks;
  these controls become available after the second pick. If a fit exceeds a
  limit, close the preview and adjust the limits or the selection. Cancel keeps
  the original picks and picking mode. Exact CSL cells already coincide and
  need no strain; near cells can be aligned afterward with the existing button.

Generated vertices are actual same-layer lattice sites and can exceed the
`Local pair distance` cutoff. Their labels record `symmetry` or `closure` when
the pair is not exactly coincident. They support counting, Undo, strain/restore
and session saving. Symmetry completion does not guarantee a primitive or
globally smallest cell; if it finds no independent second direction, pick a
third vertex and use parallelogram completion. All four vertices may still be
picked manually.

Overlapping markers from different layers are rejected: isolate one layer and
try again. Wrong-layer, repeated or invalid fourth vertices are also rejected
without removing accepted points. Read the message in the manual-cell panel
and use `Undo vertex` to correct their order.

### Reading the counts

Only the vertex layer is counted, including all its atoms, not just CSL sites.
G1/G2 counts remain separate; overlapping atoms are not merged. For local-pair
vertices, each grain uses its own actual atoms as its boundary. Purple
midpoints are selection aids. The two polygons can have different areas.

| Count | Meaning |
| --- | --- |
| Interior | Atoms strictly inside the polygon |
| Boundary | Atoms on edges or corners |
| Closed | Interior plus boundary |
| Half-open | For a parallelogram, includes two adjacent lower edges and excludes the opposite upper edges, avoiding double-counting when tiling |

The half-open region is `C1 + u(C2−C1) + v(C4−C1)` with `0 ≤ u,v < 1`.
Non-parallelograms report interior, boundary and closed counts only. A plot
label such as `40 atoms · 34 inside + 5 edge + 1 corner` describes the half-open
count: edge/corner numbers include only retained boundary atoms. `◇ layer`
identifies the layer represented by the diamond marker.

Counts cover the complete polygons, including portions outside the viewport,
and ignore display-layer toggles. Check `Apply GB side visibility to counts`
to additionally restrict them to the selected GB sides. Pan, zoom and display
rotation do not change counts or clear unfinished selections.

A geometric selection, including a parallelogram, does not itself prove
periodicity or establish a primitive CSL cell or Σ. Changing lattice, axis,
reference angle or physical strain invalidates it. Changing the local threshold
preserves selected atom pairs and counts, even when a smaller threshold hides
their near-pair markers. Leaving local matching clears cells containing local pairs.
The apply/restore workflow below preserves its own paired selection.

<a id="gui-translation"></a>

## Translating a grain or a local region

Open `Experimental` → `Translation` in either viewer.
Choose **G1** or **G2** and enter **Shift x / a₀** and **Shift y / a₀**. These are
absolute offsets in the physical analysis axes, before `Display rotation`;
rotating the view does not rotate the displacement you entered.

- **Whole grain:** click `Set whole-grain shift` to set its offset relative to
  its position before manual moves. Setting `(1, 0)` twice leaves the whole-grain
  offset at `(1, 0)`, not `(2, 0)`. Setting `(0, 0)` removes this whole-grain
  offset while preserving any local moves and pre-existing uniform deformation.
- **Rectangle:** click `Select rectangle`, then drag across the plot or click
  two opposite corners. A live preview shows the bounds. The rectangle follows
  the analysis x/y axes, so it appears rotated when the view is rotated.
  Enter an offset and click `Set rectangle shift` to move the selected grain's
  atoms inside or on the original rectangle boundary. The box follows the move
  and stays selected: changing the offset sets a new displacement from that
  selection's initial position, rather than adding to the last displacement.
  `(0, 0)` restores those atoms to their positions when the rectangle was selected.
- **Cancel or reselect:** `Clear selection` or `Esc` removes the box without
  undoing a shift already applied. Starting another rectangle, changing the
  selected grain, or setting a whole-grain shift ends the current rectangle edit.
  A new rectangle starts with zero offset and uses the atoms' current positions
  as its baseline.
- **Undo and reset:** Undo restores the selected grain's previous applied
  change. Reset clears both grains' manual moves; any pre-existing uniform
  deformation remains applied.

All axial layers participate, including hidden layers. Repeated adjustments
of the active rectangle retain its original atoms, even if they now overlap
other atoms; those other atoms are not added to the selection. Subsequent
whole-grain shifts carry previously displaced atoms along with them.
Panning or zooming regenerates the same displaced structure, including atoms
that moved into the view from outside it.

To define a shift using a vector, pick **P1**, then **P2** with `Measure vector`,
and click `Use measured vector` in `Translation`. This copies the direction
P1 → P2 and its **in-plane** length into the shift controls. Edit
`Vector length / a₀` to scale that direction; a negative length reverses it.
Then click `Set rectangle shift` or `Set whole-grain shift` to apply the result.
The direction uses physical x/y coordinates, independent of display rotation;
the P2 axial periodic image affects the out-of-plane component only and does
not change this shift. A vector with zero in-plane length cannot define a
direction. The copied direction remains available after a move clears the
measurement points; editing x/y directly switches back to coordinate input.

Moves update coincidence matching, vector measurements, cell counts and
PNG/SVG exports. Existing atom/cell selections and fitted-cell results are
cleared when the physical structure changes; the GB reference line and side
visibility settings stay fixed. Local near-pair matching remains
available; automatic periodic-cell and strain-fitting operations require
resetting the moves. If a prior uniform deformation remains after reset,
change the reference angle or lattice to restore the original base before
fitting again. A local displacement is not a uniform strain or atomic
relaxation. Changing the lattice, tilt axis or reference angle clears the moves.
`Save session…` records the applied moves and regions, and older sessions retain
their original geometry. The active rectangle edit and copied vector direction
are not saved; after importing, select a new rectangle to start a new edit.
In `strain.csv`, `displacement_1`, `displacement_2`, … record the ordered
incremental operations that reproduce each grain's final positions, including
rectangle bounds for local moves. These entries need not equal the absolute
offsets displayed by the shift controls.

<a id="gui-selected-strain"></a>

## Applying strain to a selected cell

This option becomes available after selecting four same-layer vertices in
local matching, including at least one near or generated pair. Gold exact vertices
in the same layer may be mixed in. Selecting a cell alone leaves the geometry unchanged.

1. Once all four vertices are selected, set `Selected-cell strain limit`
   (default 2%; range 0.01–10%) and `Rotation limit / grain` (default 1°;
   range 0–5°). The limits are independent; use 0° for pure symmetric strain.
2. Click `Apply bulk strain to selected cell`. Both entire grains receive
   uniform transformations and translations to align the paired vertices.
   An incompatible fourth corner, degenerate fit or exceeded limit leaves
   the original state unchanged and displays a reason near the button.
3. On success, the Near-CSL toggle is locked until you use `Restore original local structure`. Inspect the
   updated atoms, exact CSL sites and selected-layer counts. The common cell
   starts at aligned C1 and need not be primitive.
4. Scroll within the newly displayed details box. Select its text and use
   the usual copy shortcut to retain it. Details include signed principal
   strains, stretches, rigid rotations, `F/R/U` tensors, Green–Lagrange strain
   `E`, translations, area changes, residuals and common-cell vectors.
   Percentages and dimensionless tensors are labeled separately; cell vectors
   use the unrotated analysis coordinates.
5. Click `Restore original local structure` to recover the atoms and original
   paired vertices. Picking, `Undo vertex`, `Clear`, the local threshold and
   limit fields are unavailable while the fit is applied. Restore before
   editing them and applying a different fit.

`ORIENTATION` retains the reference misorientation (`Reference θ`). The details
also show current polar-frame misorientation: the reference plus G1's rigid
rotation minus G2's. Display rotation is independent of these quantities.
Pan, zoom, display rotation and worker changes preserve an applied fit.
Apply/restore clears old GB and vector selections; changing lattice, axis,
or reference angle clears the applied state.

The fit keeps the least-change solution when it satisfies the limits. If it
exceeds a limit, a bounded fallback attempts an admissible alignment. Failure
does not prove that all possible fits are inadmissible. It is an imposed geometric
transformation, not a stress-free configuration or an energy relaxation.

<a id="gui-export"></a>

## Saving the current plot

1. Finish choosing the angle, layers, view and annotations, then wait for
   pending calculations and counts. Use display rotation and the appropriate
   `Fit` action to arrange the image.
2. Scroll to the bottom of `Controls`. Leave `Clean PNG (atoms only)` unchecked
   for the annotated plot, or check it for just the visible G1/G2 atom symbols.
3. For atom-only exports, leave `White background (atoms only)` checked for
   pure white (`#ffffff`), or uncheck it for a transparent background. Transparent
   PNGs retain alpha transparency in empty areas and inside hollow symbols.
4. Click `Export PNG…`, choose a folder and a `.png` filename, then save. Normal
   export opens
   `Export dichromatic pattern` with the default name `dichromatic_pattern.png`;
   clean export opens `Export atoms only` with `dichromatic_atoms.png`.
   Cancel closes the dialog without saving.
5. Click `Export SVG…` to save the visible atoms as vector shapes, using the
   same background choice. SVG always exports atoms only, regardless of the
   `Clean PNG` checkbox; its shapes remain sharp when enlarged and can be edited
   in a vector graphics editor.

The desktop PNG is 1800 pixels wide. Normal export contains the plot, title, axes, legend
and currently displayed annotations, including display rotation and enabled grain
reference axes. Controls and their detailed result boxes are outside the exported
plot; copy their text separately when needed.

`Clean PNG (atoms only)` is off by default. When enabled, the image preserves the
current view, display rotation, grain/layer and GB-side filtering, atom colors,
symbols and sizes. It omits floating legends, reference axes and readouts,
the title, coordinate axes, grid and border, CSL highlights,
local-pair markers and links, cell outlines, GB lines and vector annotations.
Exporting leaves the live view, selections and numerical state unchanged. This
checkbox only affects PNG export. The background option defaults to white and
applies to clean PNG and SVG; ordinary annotated PNG retains its plot background.
These export preferences are not stored in `.dmap` sessions. The online app
offers the same options; its PNG dimensions follow the browser canvas resolution.
PNG and SVG are figure exports, not saved interactive sessions.

<a id="gui-session"></a>

## Saving a session and numerical tables

1. Finish the desired selections and strain application. Wait for active calculations
   if you want to save their completed results.
2. At the bottom of `Controls`, click `Save session…`, below the export buttons.
3. In the file dialog, choose a folder and filename ending in `.dmap`, then save.
   This writes one file; cancelling leaves the current session unchanged.
4. To continue later, open `ORIENTATION` and click `Import session…`. Choose the
   `.dmap` file. It replaces the current window's session, so save any current work
   you want to retain first. Invalid or unsupported files leave the current session intact.

The session retains the lattice, integer tilt axis, full-precision reference angle,
lattice constant, GB endpoints, vector endpoints and axial periodic image, manual
cell vertices, each grain's deformation gradient and translation, applied common
cell, and the original vertices needed by `Restore original local structure`.
It also retains grain/layer and GB-side visibility, selected-cell counting options,
Near-CSL and strain limits, display rotation, reference-axis visibility, grain
colors, layer symbols, per-layer sizes and the view. Older session files use
100% sizes when no sizes were saved, and default colors and symbols when those
settings were not saved.
Explicitly saved local-pair distances are restored unchanged; the 0.1 a₀ default
applies to new sessions.
If the window has a different aspect ratio, the restored view keeps its center
and expands as needed to include the saved region without distorting the lattice.
Partial selections are retained so picking can continue. Worker count stays at the
current computer's setting; atom buffers and counts are rebuilt after import.
Older files retain any previously applied common cell and affine deformation.
Loading an old automatic search leaves local matching off. Click `Restore unstrained lattices` to remove its applied deformation.

A `.dmap` file is a standard ZIP archive. Use a ZIP tool to open it (or copy it and
change the copy's extension to `.zip`). Its contents are:

| File | Contents |
| --- | --- |
| `session.json` | Versioned state used by `Import session…` |
| `counts.csv` | Each grain's selected-layer manual-cell counts: interior, boundary, closed and available half-open counts, area, and GB-filter status |
| `vectors.csv` | P1→P2 in analysis/display coordinates and applicable grain polar/lattice frames, with axial-image and length information |
| `strain.csv` | Per-grain deformation, polar rotation/stretch, Green–Lagrange strain, principal strains, translations, reference/current angles and canonical common-cell basis when available |
| `README.txt` | Table units, coordinate conventions and missing-result rules |

Open the CSV files in a spreadsheet or read them with Python's `csv` module.
Lengths are labeled in a₀ or Å, areas in a₀² or Å², and strain tensors are dimensionless.
The vector table distinguishes current spatial components from lattice `[uvw]`
coordinates. Counts are recomputed for the complete selected region, respecting
its optional GB-side filter, independently of the viewport. With fewer than four
cell vertices, `counts.csv` contains only its header; with fewer than two vector
endpoints, `vectors.csv` does the same. Unstrained grains have identity deformation
and zero strain, not a missing result. Editing a CSV does not change restored state.

For an applied common cell or an undeformed exact CSL cell, `strain.csv` also
records `canonical_cell_indices` and `canonical_cell_vectors`. The G1 integer
edge matrix uses the exact column-Hermite convention `[[a,b],[0,c]]`, with
`a,c > 0` and `0 <= b < a`; G2 receives the same integer change of basis.
This makes different bases of the same cell comparable without changing F,
grain labels or the selected UI cell. It does not fold crystal symmetries or
grain exchange, make a cell primitive, or round floating results for file identity.

PNG remains a separate figure export. The `.dmap` file contains numerical state
and tables; export a PNG as well when you need the rendered image.

## Using the Python library

The following example uses only the numerical library and NumPy. It generates
two FCC [110] grains with a 22° reference misorientation, finds exact and local
matches, and counts layer 0 inside a square.

```python
import numpy as np
from dichromatic_map import (
    get_geometry,
    projected_columns,
    same_layer_coincidence_sites,
    local_near_pairs,
    count_cell_atoms,
)

angle = 22.0
geometry = get_geometry("FCC", "110")
grain1 = projected_columns(12, 9, angle / 2, lattice="FCC", axis="110")
grain2 = projected_columns(12, 9, -angle / 2, lattice="FCC", axis="110")

sites = same_layer_coincidence_sites(grain1, grain2, tolerance=1e-6)
pairs = local_near_pairs(grain1, grain2, distance=0.1)
print("Exact sites per layer:", [len(layer_sites) for layer_sites in sites])
print("Local near pairs:", len(pairs.layers))

vertices = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]], dtype=float)
counts = count_cell_atoms(
    vertices,
    angle,
    deformations=(np.eye(2), np.eye(2)),
    lattice="FCC",
    axis="110",
    layer=0,
)
print("Axial layers:", geometry.layer_count)
print("G1/G2 layer-0 closed counts:", (counts.interior + counts.boundary)[:, 0])
print("G1/G2 layer-0 half-open counts:", counts.half_open[:, 0])
```

The square is a counting region, not a claim of crystal periodicity. Matching
uses the supplied projected columns; counting covers the complete polygon
independently of the generated viewing rectangle.

For the same FCC [110] pair, take the bisector of the closest family
pair and evaluate same-layer translations and E(L). Substitute
`choices[0]["vectors"][0]` or `choices[0]["vectors"][1]` for `choices[0]["middle"]`
to work along the G1 or G2 trace respectively.

```python
import numpy as np
from dichromatic_map import bicrystal
from dichromatic_map.boundary import boundary_options, index_boundary
from dichromatic_map.recurrence import recurrence, recurrence_curve_csv
from dichromatic_map.symmetry_cells import symmetry_cells
from dichromatic_map.registry import registry
from dichromatic_map.primary import primary
from dichromatic_map.secondary import secondary

pair = bicrystal("FCC", "110")
F = (np.eye(2), np.eye(2))
choices = boundary_options(pair, 22., F, "families", family1="111", family2="331")
for option in choices:
    print(option["planes"], option["gap"])

gb = [[0., 0.], choices[0]["middle"]]
print(index_boundary(pair, 22., F, gb)["summary"])
scan = recurrence(pair, 22., F, gb, max_length=150., tolerance=.1)
for row in scan["matches"]:
    print(row["length"], row["error"], row["step1"], row["step2"])
curve_csv = recurrence_curve_csv(scan)

reference = scan["matches"][0]
preview = symmetry_cells(pair, 22., F, gb, reference)
for cell in preview["candidates"]:
    print(cell["label"], cell["steps"], cell["atoms"])
for analyze in (registry, primary, secondary):
    result = analyze(pair, 22., F, gb, reference=reference)
    print(result["summary"])
```

For a simple-cubic example, an unrotated [100] square of side 2 a₀ contains
four atoms per grain under the half-open convention, or nine when all boundary
atoms are included:

```python
import numpy as np
from dichromatic_map import get_geometry, count_cell_atoms

geometry = get_geometry("SC", "100")
vertices = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], dtype=float)
counts = count_cell_atoms(
    vertices, 0, (np.eye(2), np.eye(2)), lattice="SC", axis="100", layer=0
)
print(geometry.layer_count)                         # 1
print(counts.half_open[:, 0])                       # [4 4]
print((counts.interior + counts.boundary)[:, 0])     # [9 9]
```

### API reference

These six functions are available directly from `dichromatic_map`:

| Function | Inputs and results |
| --- | --- |
| `get_geometry(lattice="FCC", axis="110")` | Returns the planar basis, axial period, layer count and related crystal geometry |
| `misorientation_range(axis="110", lattice="FCC")` | Returns an immutable `AngleRange` with `maximum_deg`, `period_deg` and `symmetry_order`; for [110], these are 90°, 180° and 2 |
| `projected_columns(width, height, rotation_deg, ...)` | Returns `positions` (N×2, in a₀), zero-based `layers` and reference `half_indices` (N×3, in a₀/2); accepts a view center, a 2×2 deformation and a uniform translation |
| `same_layer_coincidence_sites(grain_1, grain_2, tolerance)` | Returns one N×2 array of coincidence positions per layer; tolerance is in a₀ |
| `local_near_pairs(grain1, grain2, distance=0.1, ...)` | Returns actual endpoints `first`/`second`, layer labels, `midpoints` and `distances`; excludes exact pairs from the local overlay |
| `exact_csl_cell(angle, max_denominator=128, lattice="FCC", axis="110")` | Returns a layer-preserving common translation cell for recognized commensurate angles, otherwise `None`; `max_denominator` bounds both primitive quaternion coefficients `m` and `n`; the cell is primitive within the layer-preserving plane, not necessarily in 3D |
| `count_cell_atoms(vertices, angle, deformations, ...)` | Accepts a shared 4×2 polygon or two 2×4×2 per-grain polygons, two 2×2 deformations, optional translations and a layer index; returns per-grain/per-layer counts and per-grain areas |

The reference misorientation `angle` is in degrees, with G1/G2 rotated by
`+angle/2` and `−angle/2`. The numerical geometry and rotation functions use
the supplied angle without imposing the viewer’s reduced input range.
Projected-column deformations act after the grain
rotation; translations act after deformation. `exact_csl_cell(...).cell`
contains the two common cell vectors as columns, in a₀.

`count_cell_atoms` defaults to `layer=-1`, counting all axial layers over one
axial repeat. Specify a zero-based layer for the same counting scope as a GUI
manual cell. Count results have shape `(2, layer_count)`; unselected layers
contain zeros. Inspect `half_open_available` for each grain before using its
half-open count. `areas` contains each grain's polygon area in a₀².

For selected-cell fitting, import
`strain_selected_cell` from `dichromatic_map.strain`. Supply `vertices` with
shape `(2, 4, 2)` containing actual paired atom positions, the reference angle,
and the selected layer. Optional `percent` and `max_rotation_deg` set the
strain and rotation limits. The returned result contains the common cell,
per-grain transformations, translations, aligned vertices and fit residual.
See [implementation details](development.md) for the algorithm and tensor
conventions.

<a id="gui-troubleshooting"></a>

## Limits and troubleshooting

| Symptom | What to check |
| --- | --- |
| A control is missing | Scroll the panel, open the relevant section or switch tabs. GB-side controls appear after B1/B2; the P2 axial option appears during/after vector picking. |
| No atoms are visible | In `LAYERS`, choose `All layers`; press `F` to restore GB sides and `C` to return to the origin. Wait for any calculation to finish. |
| No gold/purple markers | Enable the same layer in both grains and check GB sides. For gold sites, try a CSL preset; for purple sites, enable local matching and check its distance. |
| `Fit cell` is unavailable, or no automatic outline appears | A compatible periodic cell must exist. Choose a CSL preset or apply a selected-cell fit, then check `Automatic common cell`. |
| A click selects the wrong grain | Check the P1/P2 label. Hide the unwanted grain/layer before picking; exactly overlapping G1/G2 atoms favor G1. |
| A manual vertex is rejected | Use gold/purple sites in one layer, isolate overlapping layers, and choose distinct vertices around the perimeter. Read the panel message; use `Undo vertex` if the ordering needs correction. |
| Selected-cell strain controls are disabled | Enable local matching and finish four same-layer vertices with at least one near pair. If a fit is already active, restore it before editing. |
| Selected-cell strain fails | Read the reason beside the button. Correct incompatible corners or revise the strain/rotation limits; the failed fit leaves the structure unchanged. |
| Counts differ from visible points | Manual counts cover the whole selected polygon in one layer; check half-open versus closed counts and `Apply GB side visibility to counts`. |
| A PNG lacks strain tables | Export contains the plot; copy text from the result boxes separately. |


Reduced axis indices must have absolute value at most 64. A geometry may have
up to 256 axial layers, and a requested region may enumerate up to 250,000
candidate columns per grain. A selection that exceeds the limit reports an
error instead of returning a partial count.

- **Viewer dependencies are missing:** run `python -m pip install ".[gui]"`
  from the downloaded project's root directory.
- **Cannot import `dichromatic_map`:** install from the project root with
  `python -m pip install .` for numerical use, or `python -m pip install ".[gui]"`
  for the viewer.
- **No display server:** use the offscreen PNG export command above.
- **Process creation is restricted:** launch with `--workers 1`.
- **View, axis or selection exceeds a limit:** reduce the view or selection
  size, or choose a lower-index axis. Counts from a partial view do not replace
  a complete selected-cell count.
