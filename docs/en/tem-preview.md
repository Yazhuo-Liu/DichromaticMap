# Simulated TEM image: fast preview

[中文](../zh/tem-preview.md) · [User guide](README.md) · [Algorithms](development.md)

The TEM preview calculates a coherent phase-contrast image from the current crystal
geometry. It uses the same NumPy calculation in the browser and Python, without
installing an additional microscopy library. This first implementation prioritizes
interactive browser use. It is a **projected phase-object approximation**, not a
multislice calculation or a quantitative prediction of an experimental HRTEM image.

## Opening and updating the preview

In the web app, expand **SIMULATED TEM** and click **TEM preview…**. In the
desktop viewer, click **Simulated TEM preview…**. Choose the specimen and its
actual elements, set the microscope parameters, then press **Simulate current view**.
Opening the controls alone does not start a calculation.

Each run captures the current field and structure. Editing the main plot or the
microscope settings leaves the displayed result unchanged until you simulate
again. Cancel discards the pending preview without changing the main pattern.
Use the PNG and raw-data buttons to export the result's recorded parameters.

## Choose a specimen

The two colored lattices in the pattern are a construction aid. Superimposing both
complete lattices would generally duplicate matter, so the TEM calculation requires
an explicit material source:

- **Grain 1** or **Grain 2** uses that complete crystal.
- **Grain boundary** uses the two points selected with `Pick GB` to divide the field.
  Arrangement 1 assigns G1 to the left of the directed B1 → B2 line and G2 to the
  right; arrangement 2 reverses the sides. Atoms exactly on the dividing line belong
  to G1 only. Select two distinct GB points before using this source.

The calculation includes every axial layer, even if its markers are hidden. Colors,
marker sizes, marker shapes and the plot's layer visibility do not change the
material. The TEM source and arrangement are independent of the plot's GB visibility
checkboxes. The viewing axis, misorientation, separate G2 lattice/axis/constant,
uniform deformation, translations and manual whole-grain or regional shifts are
retained. Display rotation determines the orientation of the resulting image.

Choose an element for each grain. **Ni is an editable initial choice**, not a chemical
identity inferred from FCC, BCC or SC. This model assigns one element to each Bravais
lattice; it does not define a multi-element basis or automatically relax a grain boundary.

## Imaging parameters

| Parameter | Initial value | Meaning |
| --- | --- | --- |
| Electron energy | 200 keV | Relativistic wavelength and electron–potential interaction strength |
| Specimen thickness | 50 Å = 5 nm | Finite material interval along the beam, starting at z = 0 |
| Defocus Δf | −100 Å = −10 nm | Negative is underfocus; positive is overfocus |
| Spherical aberration Cs | 0 mm | An ideal spherical-aberration-corrected objective |
| Objective aperture semiangle | 20 mrad | Circular limit on transmitted spatial frequencies |
| Image pixels | 256 on the longer edge | Choose 128, 256 or 512; the field aspect ratio is retained |
| Source / elements | G1 / Ni, Ni | Explicit specimen and atomic-number choices |

Lattice constants and thickness must use physical units. The pattern's field width,
height and center remain expressed in G1's a₀; the simulation converts these to Å.
Increasing the image dimensions improves sampling but does not make this approximate
scattering model quantitative. Check the reported pixel size and sampling warnings
when changing the aperture, field size or aberrations.

## Calculation and conventions

Each projected atom column receives an integer weight: the number of sites from its
axial phase in the half-open interval **0 ≤ z < thickness**. Both grains use their own
axial period and physical lattice constant. Thickness therefore counts actual lattice
sites; it is not a fractional opacity applied to markers. Projection subsequently
discards their ordering along z, so there is no propagation between individual slices.

For atomic number Z, the approximation uses a single screened Coulomb potential:

```text
V(r) = K Z exp(−r / a) / r
K = 14.3996454784 V Å
a = 0.8853 aB / Z^(1/3),     aB ≈ 0.529177 Å
```

The screening length follows Thomas–Fermi scaling. This single-exponential Yukawa
potential is not the full Thomas–Fermi solution and is not a fitted Lobato or Kirkland
atomic scattering parametrization. It provides an analytical, dependency-free preview.
For spatial frequency q measured in cycles/Å, its projected Fourier kernel is

```text
Ṽprojected(q) = 4π K Z / [(2π q)² + a⁻²].
```

Weighted columns are deposited with subpixel interpolation. FFT convolution and the
pixel-area normalization give a projected potential in V Å. The exit wave and image are

```text
ψexit = exp(i σ Vprojected)
χ(q) = π λ Δf q² + (π/2) Cs λ³ q⁴
H(q) = aperture(q) exp(−i χ(q))
I = |inverse_FFT(FFT(ψexit) H)|².
```

Here λ is in Å, σ is in radians/(V Å), and both Δf and Cs are converted to Å before
evaluating χ. For example, at 200 keV, λ ≈ 0.02507934 Å and
σ ≈ 0.0007288401 radians/(V Å). The aperture uses α ≈ λq, with mrad converted to
radians. The defocus convention corresponds to the aberration coefficient **C10 = Δf**;
abTEM's named `defocus` argument uses the opposite sign, `defocus = −C10`.

The calculation generates a padded specimen, propagates the projected wave on a finite
FFT grid and crops the requested field. Padding reduces artificial edge effects; it
does not make the field infinite or eliminate all wrap-around at large defocus or Cs.
Subpixel deposition and the finite grid also impose a sampling-dependent smoothing.

## Export and Python use

PNG stores the displayed grayscale image after automatic contrast stretching and
includes simulation metadata. It is useful for inspection and sharing; its 8-bit
values are not raw electron intensity. NPZ stores the original floating-point
`intensity` array plus JSON `metadata`, including imaging parameters, pixel/field sizes,
specimen information, display range, model identifier, orientation and warnings.

Arrays have shape **(ny, nx)**. Column index increases toward +x; **row 0 is the
upper, +y side**, matching the displayed image. Consult the exported rotation and field
metadata when relating image coordinates to the unrotated crystal model.

```python
from pathlib import Path
from dichromatic_map.tem import simulate_tem_preview

structure = {
    "lattice": "FCC",
    "axis": "110",
    "scale": 1.0,               # G2 / G1 lattice-constant ratio
    "lattice_constant": 3.52,   # G1 a0, Angstrom
    "angle_deg": 38.94244126898139,
    "width": 12.0,             # field dimensions in G1 a0
    "height": 9.0,
    "center": [0.0, 0.0],
    "display_rotation_deg": 0.0,
}
parameters = {
    "source": "grain1",
    "elements": ["Ni", "Ni"],
    "energy_kev": 200.0,
    "thickness_angstrom": 50.0,
    "defocus_angstrom": -100.0,
    "cs_mm": 0.0,
    "aperture_mrad": 20.0,
    "pixels": 256,
}
result = simulate_tem_preview(structure, parameters)
Path("tem-preview.png").write_bytes(result.to_png_bytes())
Path("tem-preview.npz").write_bytes(result.to_npz_bytes())
```

To reproduce a heterophase structure, `lattice` and `axis` can each contain two entries,
and `scale` gives a₀(G2)/a₀(G1). The structure also accepts `deformations`,
`translations` and `grain_displacements` using the existing numerical-core conventions.
For `source="boundary"`, supply two model-coordinate points in `structure["boundary"]`
and choose `parameters["arrangement"]` as 1 or 2. No display layer mask is required.

Read numerical exports without enabling Python object deserialization:

```python
import json
import numpy as np

with np.load("tem-preview.npz", allow_pickle=False) as archive:
    intensity = archive["intensity"]
    metadata = json.loads(archive["metadata"].item())
```

## Interpretation and future backends

Use this preview to explore how a projected crystal, a displacement, focus or an
aperture changes phase contrast. It omits propagation inside the specimen, dynamical
multiple scattering, calibrated atomic scattering factors, thermal diffuse scattering,
partial coherence, detector transfer functions and dose noise. Thick specimens,
heavy elements and strongly distorted or overlapping local structures require particular
care. The model does not validate whether an unrelaxed interface is physically stable.
Automatic contrast stretching can make a weak numerical contrast look strong; inspect
the raw intensity and recorded display range before comparing images.

The following existing open-source packages were evaluated for a later quantitative
backend. None is installed or bundled by this preview.

| Library | Relevant capability | Integration assessment |
| --- | --- | --- |
| [abTEM](https://github.com/abTEM/abTEM/tree/v1.0.11) | ASE atomistic structures, IAM potentials, multislice exit waves and objective CTF | Preferred future local backend. Version 1.0.11 requires Python ≥ 3.11 and NumPy ≥ 2.0, plus Numba, SciPy, FFTW, Dask and ASE; these are not available in the app's current lightweight browser runtime. GPL-3.0-or-later. |
| [Prismatic](https://github.com/prism-em/prismatic) | Compiled CPU/GPU multislice and HRTEM workflows | Suitable for larger local workloads, with a heavier C++/FFTW/HDF5 build and distribution setup. GPL v3. Its old PyPI package is not representative of all capabilities in the modern repository. |
| [PyQSTEM](https://github.com/jacobjma/PyQSTEM) | QSTEM/ASE interface for TEM, STEM and CBED | Its README states that this interface is no longer maintained and recommends abTEM. Not selected for a new integration. GPL v3. |

The NumPy preview implements analytical equations independently and copies no GPL
library code or atomic coefficient tables. A future abTEM distribution would need its
own dependency, attribution and redistribution handling; the current project license
and base installation are unchanged.

## References

- J. Madsen and T. Susi, [The abTEM code: transmission electron microscopy from first principles](https://doi.org/10.12688/openreseurope.13015.2), Open Research Europe 1:24 (2021).
- abTEM 1.0.11: [relativistic wavelength and interaction parameter](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/core/energy.py), [CTF and aberration conventions](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/transfer.py), [independent-atom potentials](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/potentials/iam.py), and [projected screened-potential Fourier forms](https://github.com/abTEM/abTEM/blob/v1.0.11/abtem/parametrizations/functions/kirkland.py).
- [abTEM release metadata](https://pypi.org/project/abtem/1.0.11/) and [license](https://github.com/abTEM/abTEM/blob/v1.0.11/LICENSE).
- [Prismatic's HRTEM build sources and required libraries](https://github.com/prism-em/prismatic/blob/master/CMakeLists.txt) and [PyQSTEM's maintenance notice](https://github.com/jacobjma/PyQSTEM/blob/master/README.md).
