"""Independent physical and export contracts for the fast HRTEM preview."""

from dataclasses import replace
from io import BytesIO
import json
import struct
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from dichromatic_map import tem


def structure(**overrides):
    return {"lattice": "FCC", "axis": "110", "lattice_constant": 3.52,
            "angle_deg": 38.94244126898139, "width": 12.0, "height": 9.0, **overrides}


def specimen(positions=(), weights=(), numbers=(), size=(16.0, 12.0)):
    return SimpleNamespace(
        positions_angstrom=np.asarray(positions, dtype=float).reshape(-1, 2),
        weights=np.asarray(weights, dtype=np.int64), atomic_numbers=np.asarray(numbers, dtype=np.int16),
        size_angstrom=size, metadata={},
    )


@pytest.mark.parametrize("energy,wavelength,sigma", [
    (200, 0.025079340436272, 0.000728840104394),
    (300, 0.019687489, 0.000652616142389),
])
def test_relativistic_wavelength_and_interaction_constant_have_angstrom_units(energy, wavelength, sigma):
    assert tem.electron_wavelength_angstrom(energy) == pytest.approx(wavelength, rel=1e-8)
    assert tem.interaction_constant(energy) == pytest.approx(sigma, rel=2e-10)


@pytest.mark.parametrize("energy", [True, None, "200", 0, 19.9, 1001, float("inf"), float("nan")])
def test_accelerating_voltage_rejects_invalid_scalars(energy):
    with pytest.raises(ValueError, match="energy_kev"):
        tem.electron_wavelength_angstrom(energy)


def test_density_deposition_preserves_count_and_uses_xy_pixel_centers():
    # Two asymmetric exact pixel centers make x/y swaps visible. A third atom
    # straddles the padded periodic edge and must retain its full contribution.
    positions = np.array([[5.0, 1.5], [9.0, 10.5], [0.0, 0.0]])
    density = tem._density_grid(positions, np.array([6, 12, 4]), (4, 6), (2, 3))
    assert density[0, 2] == 1
    assert density[3, 4] == 2
    assert density.sum() * 6 == pytest.approx(22)
    np.testing.assert_allclose(density[np.ix_([0, 3], [0, 5])], np.full((2, 2), 1 / 6))


def test_screened_projected_potential_has_correct_dc_integral_and_column_weights():
    atoms = specimen([[1.0, 2.0], [4.2, 5.8]], [3, 7], [6, 28])
    potential = tem._projected_potential(atoms, (48, 64), (.25, .25))
    # Integrating K Z exp(-r/a)/r over all 3-D space gives 4 pi K Z a².
    # The image mean is that projected integral divided by the periodic area.
    screening = .8853 * .529177210903 / np.array([6, 28])**(1 / 3)
    expected_integral = np.sum(4 * np.pi * 14.3996454784 * np.array([6, 28]) * screening**2 * [3, 7])
    assert potential.mean() * (16 * 12) == pytest.approx(expected_integral, rel=1e-12)
    np.testing.assert_allclose(
        tem._projected_potential(specimen([[1, 2], [4.2, 5.8]], [6, 14], [6, 28]), (48, 64), (.25, .25)),
        2 * potential, rtol=1e-12, atol=1e-12,
    )


def test_no_lens_or_aperture_preserves_unit_intensity_of_a_phase_only_exit_wave():
    rng = np.random.default_rng(731)
    potential = rng.normal(size=(32, 48)) * 300
    for transfer in (None, np.ones(potential.shape, dtype=complex)):
        intensity = tem._phase_object_intensity(potential, tem.interaction_constant(200), transfer)
        np.testing.assert_allclose(intensity, 1, rtol=0, atol=2e-15)


def test_a_uniform_projected_potential_cannot_create_image_contrast():
    parameters = tem.TEMParameters(cs_mm=1.0, defocus_angstrom=-500)
    transfer, _, _ = tem._objective_transfer((48, 64), (.25, .25), parameters)
    intensity = tem._phase_object_intensity(np.full((48, 64), 12345.0), tem.interaction_constant(200), transfer)
    np.testing.assert_allclose(intensity, 1, rtol=0, atol=1e-15)


def test_weak_cosine_potential_matches_analytic_ctf_sign_and_defocus_reversal():
    shape, sampling, mode = (48, 80), (.2, .3), 3
    x = np.arange(shape[1])
    cosine = np.broadcast_to(np.cos(2 * np.pi * mode * x / shape[1]), shape)
    potential_amplitude = .04  # V Å, deliberately in the weak-phase limit.
    sigma = tem.interaction_constant(200)
    wavelength = tem.electron_wavelength_angstrom(200)
    q = mode / (shape[1] * sampling[0])
    measured = []
    for defocus in (-100, 100):
        parameters = tem.TEMParameters(defocus_angstrom=defocus, cs_mm=0)
        transfer, _, _ = tem._objective_transfer(shape, sampling, parameters)
        intensity = tem._phase_object_intensity(potential_amplitude * cosine, sigma, transfer)
        amplitude = float(2 * np.mean((intensity - intensity.mean()) * cosine))
        expected = 2 * sigma * potential_amplitude * np.sin(np.pi * wavelength * defocus * q**2)
        assert amplitude == pytest.approx(expected, rel=1e-7, abs=1e-12)
        measured.append(amplitude)
    assert measured[0] < 0 < measured[1]
    assert measured[0] == pytest.approx(-measured[1], rel=1e-7)


def test_spherical_aberration_is_converted_from_millimeters_and_aperture_is_in_milliradians():
    parameters = tem.TEMParameters(cs_mm=1, defocus_angstrom=0, aperture_mrad=10)
    transfer, cutoff, _ = tem._objective_transfer((64, 64), (.5, .5), parameters)
    wavelength = tem.electron_wavelength_angstrom(200)
    q = 5 / 32
    expected_chi = np.pi / 2 * 1e7 * wavelength**3 * q**4
    assert transfer[0, 5] == pytest.approx(np.exp(-1j * expected_chi), rel=1e-12)
    assert cutoff == pytest.approx(.010 / wavelength)
    assert transfer[0, 13] == 0  # 13/32 > 10 mrad / lambda.
    assert transfer[0, 0] == 1


def test_aperture_respects_sampling_and_cannot_increase_full_field_mean_intensity():
    parameters = tem.TEMParameters(aperture_mrad=100)
    transfer, cutoff, requested = tem._objective_transfer((48, 64), (1.0, 2.0), parameters)
    assert cutoff == .25 < requested
    assert np.max(np.abs(transfer)) == pytest.approx(1)
    potential = np.random.default_rng(17).normal(size=(48, 64)) * 400
    intensity = tem._phase_object_intensity(potential, tem.interaction_constant(200), transfer)
    assert intensity.min() >= 0
    assert intensity.mean() <= 1 + 1e-14


def test_vacuum_preview_is_flat_and_export_does_not_magnify_roundoff(monkeypatch):
    monkeypatch.setattr(tem, "build_projected_specimen", lambda **kwargs: specimen(size=(63.36, 47.52)))
    result = tem.simulate_tem_preview(structure(), {"pixels": 128})
    assert result.intensity.shape == (96, 128)
    np.testing.assert_array_equal(result.intensity, np.ones((96, 128), dtype=np.float32))
    np.testing.assert_array_equal(result.display_uint8(), np.full((96, 128), 128, dtype=np.uint8))


def test_image_row_zero_is_upper_y_and_does_not_transpose_asymmetric_atoms(monkeypatch):
    def one_hydrogen(**kwargs):
        size = np.array([kwargs["width"], kwargs["height"]]) * kwargs["lattice_constant"]
        # Current field is x∈[-16,16], y∈[-12,12]. Place the atom at (5,3).
        # Pixel-center offset .125 avoids ambiguity between adjacent minima.
        return specimen([size / 2 + [5.125, 3.125]], [1], [1], tuple(size))

    monkeypatch.setattr(tem, "build_projected_specimen", one_hydrogen)
    result = tem.simulate_tem_preview(
        structure(lattice="SC", axis="100", lattice_constant=1, angle_deg=0, width=32, height=24),
        {"pixels": 128, "defocus_angstrom": -1, "elements": ["H", "H"]},
    )
    row, column = np.unravel_index(np.argmin(result.intensity), result.intensity.shape)
    assert column == 84  # (-16 + (84+.5)*.25) = 5.125.
    assert row == 35  # (+12 - (35+.5)*.25) = 3.125.


def read_png(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, compressed, metadata, dimensions = 8, b"", None, None
    while at < len(data):
        length = struct.unpack(">I", data[at:at + 4])[0]
        kind = data[at + 4:at + 8]
        chunk = data[at + 8:at + 8 + length]
        checksum = struct.unpack(">I", data[at + 8 + length:at + 12 + length])[0]
        assert checksum == zlib.crc32(kind + chunk) & 0xffffffff
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", chunk)
            assert (depth, color, compression, filtering, interlace) == (8, 0, 0, 0, 0)
            dimensions = height, width
        elif kind == b"IDAT":
            compressed += chunk
        elif kind == b"tEXt":
            key, value = chunk.split(b"\0", 1)
            assert key == b"DichromaticMap HRTEM"
            metadata = json.loads(value)
        at += length + 12
    height, width = dimensions
    rows = np.frombuffer(zlib.decompress(compressed), np.uint8).reshape(height, width + 1)
    np.testing.assert_array_equal(rows[:, 0], 0)
    return rows[:, 1:], metadata


def test_real_preview_preserves_raw_intensity_and_reproducible_png_npz_exports():
    inputs = structure(deformations=np.tile(np.eye(2), (2, 1, 1)), translations=np.zeros((2, 2)))
    result = tem.simulate_tem_preview(inputs, {"pixels": 128})
    assert result.intensity.dtype == np.float32
    assert result.intensity.min() >= 0 and result.intensity.max() > 1
    assert np.ptp(result.intensity) > .1
    assert result.metadata["pixel_size_angstrom"] == pytest.approx([.33, .33])
    assert result.metadata["field_of_view_angstrom"] == pytest.approx([42.24, 31.68])
    with np.load(BytesIO(result.to_npz_bytes()), allow_pickle=False) as archive:
        assert set(archive.files) == {"intensity", "metadata"}
        np.testing.assert_array_equal(archive["intensity"], result.intensity)
        metadata = json.loads(archive["metadata"].item())
    assert metadata == json.loads(json.dumps(result.metadata))
    repeated = tem.simulate_tem_preview(metadata["structure"], metadata["parameters"])
    np.testing.assert_array_equal(repeated.intensity, result.intensity)
    png_pixels, png_metadata = read_png(result.to_png_bytes())
    np.testing.assert_array_equal(png_pixels, result.display_uint8())
    assert png_metadata == metadata
    # Exporting never modifies the raw values or the supplied mutable inputs.
    np.testing.assert_array_equal(inputs["translations"], 0)
    np.testing.assert_array_equal(repeated.intensity, result.intensity)


def test_sampling_and_delocalization_limits_are_explicit_in_metadata():
    result = tem.simulate_tem_preview(structure(width=50, height=30),
                                      {"pixels": 128, "aperture_mrad": 100, "cs_mm": 1})
    assert result.metadata["effective_aperture_mrad"] < 100
    assert any("sampling limit" in message for message in result.metadata["warnings"])
    result = tem.simulate_tem_preview(structure(),
                                      {"pixels": 128, "cs_mm": 1, "defocus_angstrom": -500})
    assert result.metadata["estimated_max_delocalization_angstrom"] > 60
    assert any("padded margin" in message for message in result.metadata["warnings"])
    assert any("undersampled" in message for message in result.metadata["warnings"])


@pytest.mark.parametrize("parameters", [
    {"energy_kev": True}, {"thickness_angstrom": 0}, {"thickness_angstrom": 1001},
    {"defocus_angstrom": float("nan")}, {"cs_mm": float("inf")}, {"cs_mm": -11},
    {"aperture_mrad": 0}, {"aperture_mrad": 101}, {"pixels": True}, {"pixels": 128.0},
    {"pixels": 8192}, {"source": "both"}, {"source": ["grain1"]},
    {"elements": "Ni"}, {"elements": ["Ni", "Unobtainium"]},
    {"arrangement": True}, {"arrangement": 1.5}, {"defocus_nm": -10},
])
def test_invalid_tem_parameters_are_rejected_before_allocating(parameters, monkeypatch):
    monkeypatch.setattr(tem, "build_projected_specimen", lambda **kwargs: pytest.fail("Allocated invalid preview"))
    with pytest.raises(ValueError):
        tem.simulate_tem_preview(structure(), parameters)


@pytest.mark.parametrize("updates", [
    {"width": False}, {"height": float("inf")}, {"width": 0}, {"width": 151},
    {"width": .01, "height": 100}, {"width": 1e-20, "height": 1e-20},
    {"lattice_constant": "3.52"}, {"lattice_constant": 0}, {"visible_layers": [0]},
])
def test_invalid_structure_shapes_scales_or_display_filters_are_not_silently_used(updates):
    with pytest.raises(ValueError):
        tem.simulate_tem_preview(structure(**updates), {"pixels": 128})


def test_boundary_and_heterophase_settings_reach_the_shared_specimen_builder():
    result = tem.simulate_tem_preview(
        structure(lattice=["FCC", "BCC"], axis=["110", "100"], scale=.8, angle_deg=0,
                  boundary=[[-1, 0], [1, 0]], display_rotation_deg=21),
        {"pixels": 128, "source": "boundary", "elements": ["Ni", "Fe"], "arrangement": 2},
    )
    assert result.metadata["specimen"]["grain_columns"][0] > 0
    assert result.metadata["specimen"]["grain_columns"][1] > 0
    assert result.metadata["specimen"]["elements"] == ["Ni", "Fe"]
    assert result.metadata["specimen"]["lattice_constants_angstrom"] == pytest.approx([3.52, 2.816])
    assert np.all(np.isfinite(result.intensity))


def test_parameter_instance_and_mapping_have_identical_behavior():
    parameters = replace(tem.TEMParameters(), pixels=128)
    actual = tem.simulate_tem_preview(structure(), parameters)
    expected = tem.simulate_tem_preview(structure(), {"pixels": 128})
    np.testing.assert_array_equal(actual.intensity, expected.intensity)
