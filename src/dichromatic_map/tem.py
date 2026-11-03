"""Fast, NumPy-only HRTEM previews using a projected phase-object model.

This is an independent-atom screened-Coulomb approximation, not multislice.
It deliberately does not imitate a quantitative abTEM calculation: propagation
between atomic planes, thermal diffuse scattering, absorption, chemical bonding
and specimen relaxation are absent.  All lengths below are Angstrom except
the explicitly named ``cs_mm`` and ``energy_kev`` inputs.

For an atom of atomic number Z, V(r) = K Z exp(-r/a) / r with
a = 0.8853 a_B Z**(-1/3).  Its projected potential has Fourier transform
4 pi K Z / ((2 pi q)**2 + a**(-2)).  Finite-thickness column populations are
deposited on a pixel grid, the exit wave is exp(i sigma V_projected), and an
ideal coherent objective applies exp(-i chi) inside its circular aperture.
Here chi = pi lambda defocus q**2 + pi/2 Cs lambda**3 q**4; negative defocus
means underfocus.  The returned intensity is |wave|**2 relative to the incident
plane-wave intensity.  Only presentation/export to PNG rescales that intensity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from io import BytesIO
import json
from numbers import Integral, Real
import struct
import zlib

import numpy as np

from .crystal import bicrystal
from .displacements import normalize_grain_displacements
from .tem_specimen import atomic_number, build_projected_specimen


_ELECTRON_MASS = 9.1093837139e-31
_ELEMENTARY_CHARGE = 1.602176634e-19
_PLANCK = 6.62607015e-34
_LIGHT_SPEED = 299792458.0
_COULOMB_V_ANGSTROM = 14.3996454784
_BOHR_ANGSTROM = 0.529177210903
_MODEL = "screened-coulomb-projected-phase-object-v1"


def _real(value, name, lower, upper, *, lower_open=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if (not np.isfinite(value) or value > upper
            or (value <= lower if lower_open else value < lower)):
        opening = "(" if lower_open else "["
        raise ValueError(f"{name} must be in {opening}{lower:g}, {upper:g}]")
    return value


@dataclass(frozen=True)
class TEMParameters:
    """Parameters for a coherent projected-phase preview, with explicit units.

    ``pixels`` is the output's longer dimension; the shorter one follows the
    viewport aspect ratio.  ``source`` is grain1, grain2, or an explicitly split
    boundary specimen.  ``elements`` assigns one chemical element per grain;
    an FCC/BCC/SC lattice by itself does not determine chemical composition.
    """

    energy_kev: float = 200.0
    thickness_angstrom: float = 50.0
    defocus_angstrom: float = -100.0
    cs_mm: float = 0.0
    aperture_mrad: float = 20.0
    pixels: int = 256
    source: str = "grain1"
    elements: tuple[str, str] = ("Ni", "Ni")
    arrangement: int = 1

    def __post_init__(self):
        for name, lower, upper, lower_open in (
            ("energy_kev", 20.0, 1000.0, False),
            ("thickness_angstrom", 0.0, 1000.0, True),
            ("defocus_angstrom", -20000.0, 20000.0, False),
            ("cs_mm", -10.0, 10.0, False),
            ("aperture_mrad", 0.0, 100.0, True),
        ):
            object.__setattr__(self, name, _real(getattr(self, name), name, lower, upper,
                                              lower_open=lower_open))
        if (isinstance(self.pixels, (bool, np.bool_)) or not isinstance(self.pixels, Integral)
                or self.pixels not in (128, 256, 512)):
            raise ValueError("pixels must be one of the integers 128, 256, or 512")
        object.__setattr__(self, "pixels", int(self.pixels))
        if not isinstance(self.source, str) or self.source not in ("grain1", "grain2", "boundary"):
            raise ValueError("source must be grain1, grain2, or boundary")
        if (not isinstance(self.elements, (list, tuple)) or len(self.elements) != 2
                or not all(isinstance(symbol, str) for symbol in self.elements)):
            raise ValueError("elements must contain one chemical symbol for each grain")
        for symbol in self.elements:
            atomic_number(symbol)
        object.__setattr__(self, "elements", tuple(self.elements))
        if (isinstance(self.arrangement, (bool, np.bool_))
                or not isinstance(self.arrangement, Integral) or self.arrangement not in (1, 2)):
            raise ValueError("arrangement must be the integer 1 or 2")
        object.__setattr__(self, "arrangement", int(self.arrangement))

    @classmethod
    def from_mapping(cls, parameters=None):
        if isinstance(parameters, cls):
            return parameters
        if parameters is None:
            return cls()
        if not isinstance(parameters, Mapping):
            raise ValueError("TEM parameters must be an object")
        unknown = set(parameters) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("Unknown TEM parameter: " + ", ".join(sorted(map(str, unknown))))
        return cls(**parameters)


def electron_wavelength_angstrom(energy_kev):
    """Relativistic de Broglie wavelength for the accelerating voltage."""
    voltage = 1000.0 * _real(energy_kev, "energy_kev", 20.0, 1000.0)
    energy = _ELEMENTARY_CHARGE * voltage
    momentum = np.sqrt(2 * _ELECTRON_MASS * energy
                       * (1 + energy / (2 * _ELECTRON_MASS * _LIGHT_SPEED**2)))
    return float(_PLANCK / momentum * 1e10)


def interaction_constant(energy_kev):
    """Relativistic phase interaction constant in radians / (volt Angstrom)."""
    wavelength_m = electron_wavelength_angstrom(energy_kev) * 1e-10
    kinetic_energy = float(energy_kev) * 1000 * _ELEMENTARY_CHARGE
    relativistic_mass = _ELECTRON_MASS * (1 + kinetic_energy / (_ELECTRON_MASS * _LIGHT_SPEED**2))
    return float(2 * np.pi * relativistic_mass * _ELEMENTARY_CHARGE * wavelength_m
                 / _PLANCK**2 * 1e-10)


def _density_grid(positions, weights, shape, sampling):
    """Cloud-in-cell atom counts / area on pixel centers, in internal +y rows."""
    ny, nx = shape
    dx, dy = sampling
    coordinates = np.asarray(positions) / [dx, dy] - 0.5
    lower = np.floor(coordinates).astype(np.int64)
    fractions = coordinates - lower
    density = np.zeros(ny * nx, dtype=float)
    # The FFT simulation domain is periodic.  Positions near its padded outer
    # edge share density with the opposite edge, outside the displayed crop.
    for x_side, y_side in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x_weight = fractions[:, 0] if x_side else 1 - fractions[:, 0]
        y_weight = fractions[:, 1] if y_side else 1 - fractions[:, 1]
        indices = ((lower[:, 1] + y_side) % ny) * nx + ((lower[:, 0] + x_side) % nx)
        density += np.bincount(indices, weights=weights * x_weight * y_weight,
                               minlength=ny * nx)
    return density.reshape(shape) / (dx * dy)


def _projected_potential(specimen, shape, sampling):
    """Screened independent-atom potential integrated along the beam, V Å."""
    ny, nx = shape
    qx = np.fft.fftfreq(nx, d=sampling[0])
    qy = np.fft.fftfreq(ny, d=sampling[1])
    q_squared = qy[:, None]**2 + qx[None, :]**2
    spectrum = np.zeros(shape, dtype=np.complex128)
    for number in np.unique(specimen.atomic_numbers):
        select = specimen.atomic_numbers == number
        density = _density_grid(specimen.positions_angstrom[select], specimen.weights[select], shape, sampling)
        screening = 0.8853 * _BOHR_ANGSTROM / float(number)**(1 / 3)
        form_factor = 4 * np.pi * _COULOMB_V_ANGSTROM * float(number) / (
            4 * np.pi**2 * q_squared + screening**-2
        )
        spectrum += np.fft.fft2(density) * form_factor
    return np.fft.ifft2(spectrum).real


def _objective_transfer(shape, sampling, parameters):
    wavelength = electron_wavelength_angstrom(parameters.energy_kev)
    qx = np.fft.fftfreq(shape[1], d=sampling[0])
    qy = np.fft.fftfreq(shape[0], d=sampling[1])
    q_squared = qy[:, None]**2 + qx[None, :]**2
    requested_cutoff = parameters.aperture_mrad / (1000 * wavelength)
    nyquist = min(0.5 / sampling[0], 0.5 / sampling[1])
    cutoff = min(requested_cutoff, nyquist)
    cs_angstrom = parameters.cs_mm * 1e7
    phase = np.pi * wavelength * parameters.defocus_angstrom * q_squared
    phase += np.pi / 2 * cs_angstrom * wavelength**3 * q_squared**2
    transfer = np.exp(-1j * phase)
    transfer[q_squared > cutoff**2] = 0
    return transfer, float(cutoff), float(requested_cutoff)


def _phase_object_intensity(potential, sigma, transfer=None):
    # A spatially constant potential changes only an unobservable global phase.
    # Removing it also avoids losing small phase differences in thick samples.
    phase = sigma * (potential - np.mean(potential))
    wave = np.exp(1j * phase)
    if transfer is not None:
        wave = np.fft.ifft2(np.fft.fft2(wave) * transfer)
    return np.abs(wave)**2


def _maximum_delocalization(wavelength, parameters, cutoff):
    """Max |d chi / d(2 pi q)| along a radial ray, in Angstrom."""
    linear = wavelength * parameters.defocus_angstrom
    cubic = parameters.cs_mm * 1e7 * wavelength**3
    samples = [0.0, cutoff]
    if cubic and -linear / (3 * cubic) > 0:
        turning = np.sqrt(-linear / (3 * cubic))
        if turning < cutoff:
            samples.append(float(turning))
    return float(max(abs(linear * q + cubic * q**3) for q in samples))


def _display_range(intensity):
    lower, upper = (float(value) for value in np.percentile(intensity, [1, 99]))
    # Avoid magnifying roundoff into fake structure in an otherwise flat image.
    if upper - lower <= 1e-6 * max(abs(lower), abs(upper), 1.0):
        midpoint = float(np.mean(intensity))
        half_width = max(abs(midpoint), 1.0) * 0.5
        return [midpoint - half_width, midpoint + half_width]
    return [lower, upper]


def _json_value(value):
    """Copy NumPy-backed frozen inputs into portable, non-pickled metadata."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class TEMResult:
    """Raw incident-normalized intensity and its reproducible calibration.

    ``intensity[row, column]`` has row 0 at the upper (+y) image edge.  PNG
    exports use the metadata's fixed 1st/99th-percentile display range; the
    scientific NPZ always contains the unscaled floating-point values.
    """

    intensity: np.ndarray
    metadata: dict

    def display_uint8(self):
        lower, upper = self.metadata["display_range"]
        scaled = np.clip((self.intensity.astype(float) - lower) / (upper - lower), 0, 1)
        # Match the browser's Math.round for an identical Canvas/PNG display.
        return np.floor(255 * scaled + 0.5).astype(np.uint8)

    def to_npz_bytes(self):
        stream = BytesIO()
        metadata = json.dumps(self.metadata, ensure_ascii=True, allow_nan=False, sort_keys=True)
        np.savez_compressed(stream, intensity=self.intensity, metadata=np.array(metadata))
        return stream.getvalue()

    def to_png_bytes(self):
        pixels = self.display_uint8()
        height, width = pixels.shape

        def chunk(kind, data):
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

        metadata = json.dumps(self.metadata, ensure_ascii=True, allow_nan=False, sort_keys=True).encode("ascii")
        scanlines = b"".join(b"\0" + row.tobytes() for row in pixels)
        return (b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                + chunk(b"tEXt", b"DichromaticMap HRTEM\0" + metadata)
                + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


def simulate_tem_preview(structure, parameters=None):
    """Calculate a bounded HRTEM phase-object preview from a frozen structure.

    ``structure`` contains lattice/axis (a string or a pair), optional grain-2
    ``scale``, ``lattice_constant`` in Angstrom, ``angle_deg``, and the current
    display-frame ``width``, ``height``, ``center`` in units of grain 1's a0.
    It may also include ``display_rotation_deg``, each grain's ``deformations``
    and ``translations``, ``grain_displacements``, and a two-point ``boundary``.
    Visual layer filters and marker appearance are intentionally not inputs.
    The numerical field extends 25% past each image edge before cropping.
    """
    parameters = TEMParameters.from_mapping(parameters)
    if not isinstance(structure, Mapping):
        raise ValueError("TEM structure must be an object")
    allowed = {"lattice", "axis", "scale", "lattice_constant", "angle_deg", "width", "height",
               "center", "display_rotation_deg", "deformations", "translations",
               "grain_displacements", "boundary"}
    unknown = set(structure) - allowed
    if unknown:
        raise ValueError("Unknown TEM structure input: " + ", ".join(sorted(map(str, unknown))))
    for required in ("width", "height", "lattice_constant"):
        if required not in structure:
            raise ValueError(f"TEM structure requires {required}")
    width = _real(structure["width"], "width", 0.0, 150.0, lower_open=True)
    height = _real(structure["height"], "height", 0.0, 150.0, lower_open=True)
    a0 = _real(structure["lattice_constant"], "lattice_constant", 0.0, 1000.0, lower_open=True)
    longest = max(width, height)
    nx, ny = (round(parameters.pixels * dimension / longest) for dimension in (width, height))
    if min(nx, ny) < 16:
        raise ValueError("The TEM view is too narrow; both image dimensions need at least 16 pixels")
    sampling = (width * a0 / nx, height * a0 / ny)
    if min(sampling) < 1e-4:
        raise ValueError("TEM pixel sampling must be at least 0.0001 Angstrom; increase the field of view")
    pad_x, pad_y = (int(np.ceil(size / 4)) for size in (nx, ny))
    shape = (ny + 2 * pad_y, nx + 2 * pad_x)
    crystal = bicrystal(structure.get("lattice", "FCC"), structure.get("axis", "110"),
                        structure.get("scale", 1.0))
    specimen = build_projected_specimen(
        crystal=crystal, lattice_constant=a0, angle_deg=structure.get("angle_deg", 0.0),
        width=shape[1] * sampling[0] / a0, height=shape[0] * sampling[1] / a0,
        thickness_angstrom=parameters.thickness_angstrom, center=structure.get("center", (0.0, 0.0)),
        display_rotation_deg=structure.get("display_rotation_deg", 0.0),
        deformations=structure.get("deformations"), translations=structure.get("translations"),
        grain_displacements=structure.get("grain_displacements"), elements=parameters.elements,
        source=parameters.source, boundary=structure.get("boundary"), arrangement=parameters.arrangement,
    )
    potential = _projected_potential(specimen, shape, sampling)
    transfer, cutoff, requested_cutoff = _objective_transfer(shape, sampling, parameters)
    sigma = interaction_constant(parameters.energy_kev)
    full_intensity = _phase_object_intensity(potential, sigma, transfer)
    intensity = np.flipud(full_intensity[pad_y:pad_y + ny, pad_x:pad_x + nx]).astype(np.float32)
    if not np.all(np.isfinite(intensity)):
        raise ValueError("The TEM preview exceeds the supported numerical range")
    wavelength = electron_wavelength_angstrom(parameters.energy_kev)
    delocalization = _maximum_delocalization(wavelength, parameters, cutoff)
    padding = [pad_x * sampling[0], pad_y * sampling[1]]
    warnings = list(specimen.metadata.get("warnings", []))
    if requested_cutoff > cutoff * (1 + 1e-12):
        warnings.append("The requested aperture exceeds this image's sampling limit; increase pixels or reduce the field of view.")
    if delocalization > min(padding):
        warnings.append("Lens delocalization exceeds the padded margin; periodic edge artifacts may enter the image. Reduce aberrations/aperture or increase the field of view.")
    if delocalization > min(specimen.size_angstrom) / 2:
        warnings.append("The contrast transfer function is undersampled across this field. These lens settings need a larger simulated field.")
    frozen_structure = {
        "lattice": list(crystal.lattices), "axis": list(crystal.axes), "scale": float(crystal.scale),
        "lattice_constant": a0, "angle_deg": float(structure.get("angle_deg", 0.0)),
        "width": width, "height": height, "center": structure.get("center", (0.0, 0.0)),
        "display_rotation_deg": float(structure.get("display_rotation_deg", 0.0)),
        "deformations": (np.tile(np.eye(2), (2, 1, 1)) if structure.get("deformations") is None
                         else structure["deformations"]),
        "translations": (np.zeros((2, 2)) if structure.get("translations") is None
                         else structure["translations"]),
        "grain_displacements": normalize_grain_displacements(structure.get("grain_displacements")),
        "boundary": structure.get("boundary"),
    }
    metadata = {
        "model": _MODEL,
        "description": "Approximate coherent HRTEM preview; screened independent atoms and a projected phase object, not multislice.",
        "limitations": ["No propagation between atomic planes or dynamical multiple scattering",
                        "No thermal diffuse scattering, absorption, partial coherence, or detector response",
                        "Unrelaxed ideal cubic lattice; no chemical bonding or atomic relaxation",
                        "Finite periodically repeated padded field; qualitative contrast only"],
        "parameters": _json_value(asdict(parameters)),
        "structure": _json_value(frozen_structure), "shape": [ny, nx],
        "pixel_size_angstrom": list(sampling), "field_size_angstrom": [width * a0, height * a0],
        "field_of_view_angstrom": [width * a0, height * a0],
        "image_orientation": "row 0 is +y (top); columns increase along +x in the display frame",
        "intensity_units": "incident plane-wave intensity = 1; raw values are not display-normalized",
        "electron_wavelength_angstrom": wavelength,
        "interaction_constant_rad_per_volt_angstrom": sigma,
        "effective_aperture_mrad": cutoff * wavelength * 1000,
        "requested_aperture_mrad": parameters.aperture_mrad,
        "padding_angstrom": padding, "padded_shape": list(shape),
        "estimated_max_delocalization_angstrom": delocalization,
        "display_range": _display_range(intensity),
        "display_scaling": "linear 1st–99th percentile; constant images use a stable mid-gray range",
        "specimen": specimen.metadata, "warnings": warnings,
    }
    # Keep the export/worker contract honest even if future metadata gains a
    # non-JSON value.  This never converts raw scientific data to strings.
    json.dumps(metadata, allow_nan=False)
    return TEMResult(intensity, metadata)
