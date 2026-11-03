"""The TEM bridge preserves calibrated pixels and standalone result exports."""

from copy import deepcopy
from io import BytesIO
import json
import struct

import numpy as np
import pytest

from .test_web_state_contract import bridge


def request():
    return {
        "structure": {
            "lattice": ["FCC", "BCC"], "axis": ["110", "100"], "scale": 0.82,
            "lattice_constant": 3.52, "angle_deg": 17.0,
            "width": 4.0, "height": 2.0, "center": [0.2, -0.1],
            "display_rotation_deg": 23.0,
            "deformations": [[[1.01, .02], [0, 1]], [[1, 0], [0, 1]]],
            "translations": [[.1, -.2], [0, 0]],
            "grain_displacements": [[{"delta": [.15, 0], "bounds": [-1, 1, -1, 1]}], []],
            "boundary": [[-1, 0], [1, 0]],
        },
        "parameters": {
            "energy_kev": 200, "thickness_angstrom": 8,
            "defocus_angstrom": -100, "cs_mm": 0, "aperture_mrad": 20,
            "pixels": 128, "source": "boundary", "elements": ["Ni", "Fe"],
            "arrangement": 1,
        },
    }


def test_typed_tem_bridge_matches_shared_core_and_exports_raw_image(bridge):
    from dichromatic_map.tem import simulate_tem_preview

    incoming = request()
    before = deepcopy(incoming)
    native = simulate_tem_preview(incoming["structure"], incoming["parameters"])
    payload = bridge.web_tem(json.dumps(incoming))
    assert incoming == before
    assert (payload["height"], payload["width"]) == native.intensity.shape
    assert payload["width"] == 128 and payload["height"] == 64
    assert payload["intensity"].dtype == np.float32
    assert payload["intensity"].flags.c_contiguous
    assert payload["intensity"].ndim == 1
    np.testing.assert_array_equal(payload["intensity"].reshape(native.intensity.shape), native.intensity)
    native_metadata = json.loads(json.dumps(native.metadata))
    assert json.loads(payload["metadata"]) == native_metadata
    assert payload["npz"].dtype == np.uint8
    assert payload["png"].dtype == np.uint8
    with np.load(BytesIO(payload["npz"].tobytes()), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["intensity"], native.intensity)
        assert json.loads(str(archive["metadata"])) == native_metadata
    png = payload["png"].tobytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (payload["width"], payload["height"])


def test_json_tem_adapter_retains_row_order_without_mutating_structure(bridge):
    incoming = request()
    binary = bridge.web_tem(json.dumps(incoming))
    json_result = json.loads(bridge.web_dispatch(json.dumps({"action": "tem", **incoming})))
    actual = np.array(json_result["intensity"], dtype=np.float32)
    assert actual.shape == (binary["height"], binary["width"])
    assert np.isfinite(actual).all() and np.all(actual >= 0)
    np.testing.assert_array_equal(actual.ravel(), binary["intensity"])
    assert json_result["metadata"] == json.loads(binary["metadata"])


def test_tem_source_is_explicit_and_does_not_mix_grains(bridge):
    incoming = request()
    incoming["parameters"]["source"] = "grain1"
    original = bridge._tem(incoming)
    incoming["parameters"]["elements"][1] = "Au"
    incoming["structure"]["translations"][1] = [1.7, -.2]
    same_grain = bridge._tem(incoming)
    np.testing.assert_array_equal(original["intensity"], same_grain["intensity"])
    incoming["parameters"]["source"] = "grain2"
    other_grain = bridge._tem(incoming)
    assert not np.allclose(original["intensity"], other_grain["intensity"])


@pytest.mark.parametrize("parameters", [
    {"energy_kev": True}, {"thickness_angstrom": -1},
    {"defocus_angstrom": float("nan")}, {"pixels": 123},
    {"source": "overlay"}, {"elements": ["Ni", "not-an-element"]},
    {"backend": "abtem"},
])
def test_tem_invalid_inputs_do_not_produce_a_preview(bridge, parameters):
    incoming = request()
    incoming["parameters"].update(parameters)
    with pytest.raises(ValueError):
        bridge.web_tem(json.dumps(incoming))


def test_tem_rejects_display_only_filters_in_the_physical_snapshot(bridge):
    incoming = request()
    incoming["structure"]["visible_layers"] = [[], []]
    with pytest.raises(ValueError):
        bridge._tem(incoming)


@pytest.mark.parametrize("incoming", [{}, {"structure": {}, "extra": True}, []])
def test_tem_rejects_malformed_request_envelopes(bridge, incoming):
    with pytest.raises(ValueError):
        bridge.web_tem(json.dumps(incoming))
