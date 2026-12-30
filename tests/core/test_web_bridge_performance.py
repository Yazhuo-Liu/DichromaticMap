"""Check the browser's buffered adapter against its public JSON API."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def bridge():
    path = Path(__file__).resolve().parents[2] / "site/web_bridge.py"
    spec = importlib.util.spec_from_file_location("performance_web_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("overrides", [
    {},
    {"angle": 0},
    {"angle": 22, "local_matching": True, "local_distance": .1},
    {"axis": "1 -1 3", "width": 6, "height": 4},
    {"deformations": [[[1.002, .001], [.001, .998]], [[.999, 0], [0, 1.001]]],
     "translations": [[.125, -.0625], [-.08, .02]], "local_matching": True},
    {"center": [37.125, -32.875], "width": 6, "height": 4},
    {"center": [.123456, .234567], "width": .0001, "height": .0001,
     "local_matching": True, "local_distance": 1e-6},
])
def test_render_buffers_match_json_coordinates_indices_and_metadata(bridge, overrides):
    request = {"action": "render", "lattice": "FCC", "axis": "110",
               "angle": 38.94244126898139, "width": 12, "height": 9, **overrides}
    serialized = json.dumps(request)
    legacy = json.loads(bridge.web_dispatch(serialized))
    buffered = bridge.web_render(serialized)
    for grain, expected in zip(buffered["grains"], legacy["grains"]):
        assert grain.dtype == np.float64 and grain.flags.c_contiguous
        np.testing.assert_array_equal(grain.reshape(-1, 6), np.asarray(expected).reshape(-1, 6))
    np.testing.assert_array_equal(buffered["coincidences"].reshape(-1, 3),
                                  np.asarray(legacy["coincidences"]).reshape(-1, 3))
    if legacy["local"] is None:
        assert buffered["local"] is None
    else:
        np.testing.assert_array_equal(buffered["local"].reshape(-1, 5),
                                      np.asarray(legacy["local"]).reshape(-1, 5))
    assert json.loads(buffered["metadata"]) == {
        key: value for key, value in legacy.items() if key not in {"grains", "coincidences", "local"}}
