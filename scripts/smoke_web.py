"""Run the built web adapter against the same core package shipped to Pages."""

import json
from pathlib import Path
import runpy
import sys
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "site" / "_build" / "vendor" / "dichromatic_map.zip"))
dispatch = runpy.run_path(str(ROOT / "site" / "_build" / "web_bridge.py"))["web_dispatch"]


def call(action, **kwargs):
    return json.loads(dispatch(json.dumps({"action": action, **kwargs})))


info = call("metadata", lattice="FCC", axis="110")
assert info["layers"] == 2 and info["max_angle"] == 90
for lattice in ("SC", "FCC", "BCC"):
    for axis in ("100", "110", "111", "112"):
        assert call("metadata", lattice=lattice, axis=axis)["layers"] >= 1
assert call("metadata", lattice="FCC", axis="1 -1 3")["axis"] == "1 -1 3"
angle = next(p["angle"] for p in info["presets"] if p["name"] == "Σ9")
rendered = call("render", lattice="FCC", axis="110", angle=angle,
                width=12, height=9, center=[0, 0])
assert len(rendered["grains"][0]) > 200
assert len(rendered["coincidences"]) > 10
assert rendered["exact_cell"] is not None
assert len(rendered["grains"][0][0]) == 6
cell = rendered["exact_cell"]["cell"]
v1, v2 = [cell[0][0], cell[1][0]], [cell[0][1], cell[1][1]]
corners = [[0, 0], v1, [v1[0] + v2[0], v1[1] + v2[1]], v2]
counted = call("count", polygons=[corners, corners], angle=angle,
               deformations=[[[1, 0], [0, 1]], [[1, 0], [0, 1]]],
               translations=[[0, 0], [0, 0]], lattice="FCC", axis="110", layer=0)
assert counted["interior"][0][0] >= 0
fit = call("fit_selected", polygons=[corners, corners], angle=angle,
           lattice="FCC", axis="110", layer=0, percent=2, rotation=1)
assert fit["residual"] < 1e-8
atom1, atom2 = rendered["grains"][0][:2]
vector = call("vector", atoms=[
    {"position": atom1[:2], "grain": 0, "layer": int(atom1[2]), "half_indices": atom1[3:]},
    {"position": atom2[:2], "grain": 0, "layer": int(atom2[2]), "half_indices": atom2[3:]},
], axial_repeat=0, angle=angle, lattice="FCC", axis="110",
    deformations=[[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
assert vector["length"] > 0
assert not vector["vectors"]["G1"]["strained"]
assert "[" in vector["vectors"]["G1"]["current_formatted"]
assert vector["lines"][0]["text"].startswith("Crystal P1→P2 · G1-")
assert {line["grain"] for line in vector["lines"]} == {None, 0}
assert ("· in-plane: " in vector["lines"][2]["text"]) == vector["split"]
assert "[" in vector["vectors"]["G1"]["in_plane"]["current_formatted"]
local = call("render", lattice="FCC", axis="110", angle=22,
             width=12, height=9, center=[0, 0], local_matching=True, local_distance=0.1)
assert local["local"]
gb = dict(lattice="FCC", axis="110", angle=22, deformations=[[[1, 0], [0, 1]]] * 2)
options = call("boundary_options", **gb, mode="families", family1="{111}", family2="{331}")
assert len(options) == 4 and abs(options[0]["gap"] - .001713674) < 1e-9
indexed = call("index_boundary", **gb, boundary=[[0, 0], options[0]["middle"]], max_index=3)
assert [g["candidates"][0]["plane"] for g in indexed["grains"]] == ["(1 −1 1)", "(3 −3 1)"]
plane = call("boundary_options", **gb, mode="plane", grain=0, plane="1 -1 1")[0]
np.testing.assert_allclose(plane["middle"], options[0]["vectors"][0])
inclined = call("boundary_options", **gb, mode="inclination", inclination=30)[0]
np.testing.assert_allclose(inclined["middle"], [np.sqrt(3)/2, .5])
period = call("recurrence", **gb, boundary=[[0, 0], options[0]["middle"]])
match = period["matches"][0]
assert abs(match["length"] - 6.14406918065) < 1e-9 and abs(match["error"] - .020345030486) < 1e-9
assert match["k1"] == [-5, -5] and match["k2"] == [-2, -6]
np.testing.assert_array_equal(period["error"], np.maximum(period["d1"], period["d2"]))
assert min(abs(x - match["length"]) for x in period["lengths"]) < 1e-12
assert len(period["csv"].splitlines()) == 1 + len(period["matches"])
preview = call("symmetry_cells", **gb, boundary=[[0, 0], options[0]["middle"]], reference=match)
assert len(preview["candidates"]) == 2
for choice in preview["candidates"]:
    assert choice["eligible"] and choice["atoms"] == [40, 40]
    np.testing.assert_allclose(np.asarray(choice["vertices"])[:, 1], [match["v1"], match["v2"]])
strip = call("registry", **gb, boundary=[[0, 0], options[0]["middle"]],
             mode="ordered", length=10., layer=1, reference=match)
assert strip["pairs"] and strip["unmatched"] and strip["layer_pairs"] == [[1, 1]]
assert len(strip["csv"].splitlines()) == 1 + len(strip["pairs"]) + len(strip["unmatched"])
np.testing.assert_allclose(strip["reference_delta"], [match["parallel"], match["normal"]])
for pair in strip["pairs"]:
    raw = np.subtract(pair["p1"], pair["p2"])
    np.testing.assert_allclose([pair["dt"], pair["dn"]], [raw @ strip["tangent"], raw @ strip["normal"]])
    assert pair["dz"] == 0
for mode in ("mutual", "directed"):
    sample = call("registry", lattice="BCC", axis="100", angle=0, deformations=gb["deformations"],
                  boundary=[[0, 0], [1, 0]], mode=mode, length=4., translations=[[.2, 0], [0, 0]])
    assert sample["pairs"] and all(abs(pair["dt"] - .2) < 1e-10 for pair in sample["pairs"])
for anchor in (0, 1):
    primary = call("primary", **gb, boundary=[[0, 0], options[0]["middle"]], family="111",
                   anchor=anchor, reference=match)
    assert [plane["counts"] for plane in primary["planes"]] == [[-10, -8], [0, 4]]
    assert [plane["intersections"] for plane in primary["planes"]] == [[10, 7], [0, 3]]
    np.testing.assert_allclose(primary["closure"], [1.5, -1.5, 1.])
    assert primary["solutions"] and "frank_bilby" in primary["csv"]
    for decomposition in primary["solutions"]:
        total = sum(np.array(term["half"])*term["count"] for term in decomposition["terms"])
        np.testing.assert_allclose(total/2, primary["closure"])
different = dict(lattice="BCC", axis="100", lattice2="SC", axis2="100", ratio=1.,
                 angle=0., deformations=gb["deformations"], boundary=[[0, 0], [1, 0]])
shared = call("recurrence", **different, max_length=2., tolerance=0.)["matches"][0]
counts = call("primary", **different, family="100", reference=shared)
assert [2, 1] in [p["counts"] for p in counts["planes"]]
assert counts["closure"] is None and not counts["solutions"]
flat = call("secondary", **different, reference=shared)
assert flat["spacing"] is None and flat["rate"] == 0
for mode, factor in (("strict", 10), ("relative", 20)):
    model = call("secondary", **gb, boundary=[[0, 0], options[0]["middle"]], reference=match,
                 phase0=-.25, mode=mode, max_length=140.)
    assert model["counts"] == [5, 2] and model["factor"] == factor
    np.testing.assert_allclose(model["b"], match["s1"]/factor)
    np.testing.assert_allclose(model["spacing"], 1/abs(factor*(1/match["s1"] - 1/match["s2"])))
    assert model["phase"][-1]["s"] == 140. and model["phase"][0]["cycles"] == -.25
    assert all(-.5 <= row["wrapped"]/model["b"] < .5 for row in model["phase"])
    assert len(model["csv"].splitlines()) == 1 + len(model["phase"])
try:
    call("recurrence", **gb, boundary=[[0, 0], [1, 0]],
         grain_displacements=[[{"bounds": [0, 1, 0, 1], "delta": [.2, 0]}], []])
except ValueError as error:
    assert "regional" in str(error)
else:
    raise AssertionError("Regionally translated samples cannot use the bulk GB analysis")
deformations = [[[1.013, 0], [0, 1]], [[0.987, 0], [0, 1]]]
strained_render = call("render", lattice="FCC", axis="110", angle=22,
                       width=12, height=9, center=[0, 0],
                       deformations=deformations)
strained_atom1, strained_atom2 = strained_render["grains"][0][:2]
strained_vector = call("vector", atoms=[
    {"position": atom[:2], "grain": 0, "layer": int(atom[2]), "half_indices": atom[3:]}
    for atom in (strained_atom1, strained_atom2)
], axial_repeat=0, angle=22, lattice="FCC", axis="110",
    deformations=deformations)["vectors"]["G1"]
assert strained_vector["strained"]
assert strained_vector["current_formatted"].startswith("≈ a₀[")
assert strained_vector["lattice_formatted"] == "1/2[1 -1 0]"
other_grain_atom = strained_render["grains"][1][0]
cross_grain_vectors = call("vector", atoms=[
    {"position": strained_atom1[:2], "grain": 0, "layer": int(strained_atom1[2]),
     "half_indices": strained_atom1[3:]},
    {"position": other_grain_atom[:2], "grain": 1, "layer": int(other_grain_atom[2]),
     "half_indices": other_grain_atom[3:]},
], axial_repeat=0, angle=22, lattice="FCC", axis="110",
    deformations=deformations)["vectors"]
assert set(cross_grain_vectors) == {"G1", "G2"}
assert all(vector["strained"] and "[" in vector["lattice_formatted"]
           for vector in cross_grain_vectors.values())

visible = [[0, 1], [0, 1]]
browser_state = {
    "lattice": "FCC", "axis": "110", "angle": angle, "a0": 3.52,
    "mode": "idle", "display_rotation": 0, "reference_axes": True,
    "colors": ["#468ec6", "#ef643f"], "symbols": info["symbols"],
    "sizes": [1, 1], "visible_layers": visible, "boundary": [],
    "gb_max_index": 17, "atoms": [], "manual": [], "manual_local_cutoff": None,
    "gb_max_length": 23.5, "gb_tolerance": 0,
    "axial_repeat": 0, "near_enabled": False,
    "near_cell": None,
    "deformations": [[[1, 0], [0, 1]], [[1, 0], [0, 1]]],
    "translations": [[0, 0], [0, 0]],
}
settings = {
    "region_states": [True] * 4, "manual_visible": False,
    "show_common_cell": False, "local_distance": 0.1,
    "manual_strain_percent": 2, "manual_rotation_deg": 1,
}
encoded = call("save_session", state=browser_state, settings=settings,
               view_range=[-6, 6, -4.5, 4.5])
loaded = call("load_session", bytes=encoded)
assert loaded["state"]["parameters"]["axis"] == "110"
assert loaded["settings"]["local_distance"] == 0.1
assert loaded["state"]["gb_max_index"] == 17
assert loaded["state"]["gb_max_length"] == 23.5 and loaded["state"]["gb_tolerance"] == 0
# A calculated alignment within the manual input snap tolerance of Σ33a
# must retain the actual angle through rendering and a file round trip.
aligned = call("boundary_options", **gb, mode="families", family1="9 9 17",
               family2="13 13 12")[0]["alignment"]
assert abs(aligned["angle"] - 20.04470934769067) < 1e-12
aligned_state = dict(browser_state, angle=aligned["angle"], boundary=[[0., 0.], aligned["vector"]])
saved = call("save_session", state=aligned_state, settings=settings, view_range=[-6, 6, -4.5, 4.5])
reloaded = call("load_session", bytes=saved)["state"]
assert reloaded["parameters"]["angle_deg"] == aligned["angle"]
image = call("render", lattice="FCC", axis="110", angle=aligned["angle"],
             width=12, height=9, center=[0, 0])
assert image["angle"] == aligned["angle"] and image["exact_cell"] is None
manual_state = dict(browser_state)
manual_state["manual"] = [
    {"position": point, "layer": 0, "source": "CSL",
     "endpoints": [point, point]} for point in corners
]
encoded_manual = call("save_session", state=manual_state, settings=settings,
                      view_range=[-6, 6, -4.5, 4.5])
assert len(call("load_session", bytes=encoded_manual)["state"]["manual_vertices"]) == 4
strained_state = dict(manual_state)
strained_state["near_cell"] = fit["cell"]
strained_state["manual_original"] = manual_state["manual"]
strained_state["manual_fit"] = fit
strained_state["deformations"] = [fit["cell"]["f1"], fit["cell"]["f2"]]
strained_state["translations"] = fit["translations"]
encoded_fit = call("save_session", state=strained_state, settings=settings,
                   view_range=[-6, 6, -4.5, 4.5])
assert call("load_session", bytes=encoded_fit)["state"]["manual_strain_fit"] is not None

from dichromatic_map.crystal import projected_columns
from dichromatic_map.matching import local_near_pairs
first = projected_columns(25, 20, 11)
second = projected_columns(25, 20, -11)
pairs = local_near_pairs(first, second, 0.05)
indices = np.flatnonzero(pairs.layers == 1)
chosen = [indices[np.argmin(np.linalg.norm(pairs.midpoints[indices] - target, axis=1))]
          for target in ([0, 5.6], [-2.5, 0], [0, -5.6], [2.5, 0])]
original_pairs = np.stack((pairs.first[chosen], pairs.second[chosen]))
real_fit = call("fit_selected", polygons=original_pairs.tolist(), angle=22,
                lattice="FCC", axis="110", layer=1, percent=2, rotation=1)
original_vertices = [
    {"position": np.mean(original_pairs[:, i], axis=0).tolist(), "layer": 1,
     "source": "local", "endpoints": original_pairs[:, i].tolist()}
    for i in range(4)
]
current_vertices = [
    {"position": np.mean(np.asarray(real_fit["vertices"])[:, i], axis=0).tolist(),
     "layer": 1, "source": "CSL",
     "endpoints": np.asarray(real_fit["vertices"])[:, i].tolist()}
    for i in range(4)
]
real_state = dict(browser_state)
real_state.update(angle=22, near_enabled=True,
                  near_cell=real_fit["cell"],
                  deformations=[real_fit["cell"]["f1"], real_fit["cell"]["f2"]],
                  translations=real_fit["translations"],
                  manual=current_vertices, manual_original=original_vertices,
                  manual_fit=real_fit, manual_unstrained_cutoff=0.05)
encoded_real = call("save_session", state=real_state, settings=settings,
                    view_range=[-6, 6, -4.5, 4.5])
loaded_fit = call("load_session", bytes=encoded_real)["state"]
assert loaded_fit["manual_strain_fit"] is not None
assert loaded_fit["manual_local_cutoff"] is None and loaded_fit["manual_unstrained_cutoff"] == .05

# Two different grains: FCC [110] / BCC [111] with a0(alpha-Fe)/a0(gamma-Fe).
fe = dict(lattice="FCC", axis="110", lattice2="BCC", axis2="111", ratio=2.87 / 3.59)
fe_info = call("metadata", **fe)
assert not fe_info["homophase"] and fe_info["grain_layers"] == [2, 3]
assert [preset["name"] for preset in fe_info["presets"]] == ["KS"]
ks = fe_info["default_angle"]
fe_render = call("render", **fe, angle=ks, width=12, height=9, center=[0, 0],
                 local_matching=True, local_distance=0.1)
assert set(fe_render["local_partners"]) == {0, 1, 2}
assert len(fe_render["coincidence_partners"]) == len(fe_render["coincidences"])
# Manually chosen KS supercell edges in the two same-layer lattice bases.
from dichromatic_map.cells import bases
b1, b2 = bases(ks, ("FCC", "BCC"), ("110", "111"), fe["ratio"])
corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
polygons = [(corners @ (basis @ indices).T).tolist() for basis, indices in
            ((b1, [[-3, -4], [2, -2]]), (b2, [[3, 0], [-1, 3]]))]
fe_fit = call("fit_selected", **fe, angle=ks, polygons=polygons, layer=[0, 0], percent=2, rotation=0)
assert fe_fit["residual"] < 1e-8 and 0 < fe_fit["cell"]["max_strain"] <= 0.02
fe_state = dict(browser_state, **fe, angle=ks, symbols=fe_info["symbols"], sizes=[1, 1, 1],
                visible_layers=[[0, 1], [0, 1, 2]], near_enabled=True)
fe_loaded = call("load_session", bytes=call("save_session", state=fe_state, settings=settings,
                                             view_range=[-6, 6, -4.5, 4.5]))["state"]
assert fe_loaded["parameters"]["lattice2"] == "BCC" and fe_loaded["parameters"]["axis2"] == "111"
assert fe_loaded["parameters"]["lattice_ratio"] == fe["ratio"]
assert fe_loaded["near_enabled"]

print("Web adapter smoke passed: geometry, CSL, local matching, count, vector, strain, .dmap, FCC/BCC")
