"""Registry oracles built from cubic half-indices and explicit alignments."""

import csv
from io import StringIO
import json
from math import gcd

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.boundary import boundary_options
from dichromatic_map.cells import bases
from dichromatic_map.crystal import GeometryLimitError
from dichromatic_map.recurrence import recurrence
from dichromatic_map.registry import registry, registry_csv


I = np.array([np.eye(2)] * 2)
LINE = [[0, 0], [1, 0]]
SC = bicrystal("SC", "001")


def _cubic_sites(c, g, angle, f, shift, frame, origin):
    """Independent 3D enumeration of actual sites from the Bravais conditions."""
    geometry = c.geometries[g]
    a = np.arange(-20, 21)
    h = np.stack(np.meshgrid(a, a, a), axis=-1).reshape(-1, 3)
    allowed = {"SC": (h % 2 == 0).all(axis=1), "FCC": h.sum(axis=1) % 2 == 0,
               "BCC": (h % 2 == h[:, :1] % 2).all(axis=1)}
    h = h[allowed[geometry.lattice]]
    height = h @ geometry.axis_indices
    h = h[(height >= 0) & (height < geometry.axial_repeat_half_indices @ geometry.axis_indices)]
    phi = np.deg2rad((1 - 2*g) * angle/2)
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    xyz = h @ geometry.frame * c.scales[g] / 2
    xy = xyz[:, :2] @ rotation.T @ f.T + shift
    s, q = ((xy - origin) @ frame.T).T
    inside = (-1 <= s) & (s <= 3.5) & (abs(q) <= .8)
    return h[inside], np.column_stack([xy[inside], xyz[inside, 2]])


@pytest.mark.parametrize("lattice,axis", [("SC", "001"), ("FCC", "110"), ("BCC", "111"),
                                          ("BCC", "-1 2 3"), ("FCC", "1 1 -3")])
@pytest.mark.parametrize("mode", ["directed", "mutual"])
def test_current_signed_pair_vectors_agree_with_independent_3d_oracle(lattice, axis, mode):
    c = bicrystal(lattice, axis)
    f = np.array([[[1., .18], [-.1, .97]], [[1.07, -.15], [.08, .92]]])
    shifts = np.array([[.22, -.08], [-.3, .09]])
    origin = np.array([-.32, .19])
    frame = np.array([[.8, -.6], [.6, .8]])
    angle = 27.12
    result = registry(c, angle, f, [origin, origin + frame[0]], translations=shifts,
                      mode=mode, start=-1., length=4.5, width=.8, cutoff=.85)
    (h1, p1), (h2, p2) = [_cubic_sites(c, g, angle, f[g], shifts[g], frame, origin)
                           for g in range(2)]
    assert result["site_counts"] == [len(h1), len(h2)]
    d = p1[:, None, :] - p2[None, :, :]
    distances = np.linalg.norm(d, axis=2)
    distances[abs(d[:, :, 2]) > 1e-12] = np.inf
    accepted = (distances <= .85) & (distances == distances.min(axis=1, keepdims=True))
    if mode == "mutual":
        accepted &= distances == distances.min(axis=0, keepdims=True)
    expected = {(tuple(h1[i]), tuple(h2[j])): d[i, j] for i, j in zip(*np.where(accepted))}
    assert len(result["pairs"]) == len(expected)
    for pair in result["pairs"]:
        v = expected.pop((tuple(pair["half1"]), tuple(pair["half2"])))
        np.testing.assert_allclose(pair["vector"], v, atol=1e-13)
        np.testing.assert_allclose([pair["dt"], pair["dn"]], frame @ v[:2], atol=1e-13)
        assert pair["distance"] == pytest.approx(np.linalg.norm(v))
        assert pair["dz"] == 0
        assert pair["layer"] == pair["layer2"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mode", ["mutual", "directed", "ordered"])
def test_fcc_22_degree_5_to_2_actual_row_translation_and_reference_delta(mode):
    c = bicrystal()
    option = boundary_options(c, 22., I, "families", family1="111", family2="331")[0]
    boundary = [[0, 0], option["middle"]]
    match = recurrence(c, 22., I, boundary)["matches"][0]
    r = registry(c, 22., I, boundary, mode=mode, reference=match)
    np.testing.assert_allclose(r["reference_delta"], [match["parallel"], match["normal"]], atol=1e-13)
    assert r["row_steps"] == registry(c, 22., I, boundary)["row_steps"]
    for g, vector in enumerate(([-1, 1, 2], [-1, 1, 6])):
        np.testing.assert_array_equal(c.geometries[g].basis_half_indices @ r["row_steps"][g], vector)
    rows = [p for p in r["pairs"] if p["layer"] == p["row1"] == p["row2"] == 0]
    origin, after = rows[:2]
    assert origin["distance"] == 0
    assert after["half1"] == [-5, 5, 10] and after["half2"] == [-2, 2, 12]
    np.testing.assert_allclose([after["dt"], after["dn"]], r["reference_delta"], atol=1e-13)
    assert after["distance"] <= 2 * match["error"] + 1e-13


def test_principal_heights_are_not_layer_numbers_or_projected_coincidences():
    # G1 [110] and G2 [211] share the height sqrt(1/2) on different layer IDs.
    c = bicrystal("SC", ("110", "211"), np.sqrt(3)/2)
    result = registry(c, 0, I, LINE, layer=1, cutoff=1.2)
    assert result["layer_pairs"] == [[1, 2]]
    assert result["pairs"] and "Axial periods differ" in result["summary"]
    for pair in result["pairs"]:
        assert (pair["layer"], pair["layer2"]) == (1, 2)
        assert abs(pair["dz"]) < 1e-13
    c = bicrystal(("FCC", "BCC"), ("110", "111"), 1.2)
    assert registry(c, 0, I, LINE)["layer_pairs"] == [[0, 0]]
    with pytest.raises(ValueError, match="height"):
        registry(c, 0, I, LINE, layer=1)


def test_regional_history_imports_distant_atoms_with_distinct_reference_ids_without_mutation():
    moves = [[], [{"delta": [-1000, 0], "bounds": [999.9, 1000.1, -.1, .1]},
                  {"delta": [.12, -.04], "bounds": [-.1, .1, -.1, .1]}]]
    supplied = json.dumps(moves)
    result = registry(SC, 0, I, LINE, grain_displacements=moves, width=.1, length=.5)
    assert json.dumps(moves) == supplied
    assert result["site_counts"] == [1, 2]
    assert {pair["id2"] for pair in result["pairs"]} == {"G2[0,0,0]", "G2[2000,0,0]"}
    assert all(p["tie"] and p["competing"] for p in result["pairs"])
    for p in result["pairs"]:
        np.testing.assert_allclose([p["dt"], p["dn"]], [-.12, .04])
    with pytest.raises(ValueError, match="regional"):
        registry(SC, 0, I, LINE, grain_displacements=moves, reference={"k1": [1, 0]})


def test_directed_many_to_one_and_mutual_with_unmatched_and_competitors_csv():
    c = bicrystal("SC", "001", 1.8)
    directed = registry(c, 0, I, LINE, width=.1, length=2.5, cutoff=.85, mode="directed")
    mutual = registry(c, 0, I, LINE, width=.1, length=2.5, cutoff=.85)
    assert len(directed["pairs"]) == 3 and not directed["unmatched"]
    assert len({p["id2"] for p in directed["pairs"]}) == 2
    assert len(mutual["pairs"]) == 2 and len(mutual["unmatched"]) == 1
    assert mutual["unmatched"][0]["reason"] == "competition"
    output = list(csv.DictReader(StringIO(registry_csv(mutual))))
    assert [r["status"] for r in output] == ["pair", "pair", "unmatched"]
    assert all(None not in r and None not in r.values() for r in output)
    assert output[1]["competing"] == output[2]["id1"]
    assert output[2]["competing"] == output[1]["id2"]
    assert int(output[1]["branch_i"]) == int(output[1]["branch_j"]) == 0


def test_equal_distance_alternatives_and_ordered_gaps():
    for mode in ("mutual", "directed", "ordered"):
        r = registry(SC, 0, I, LINE, width=.1, length=4, translations=[[0, 0], [.5, 0]], mode=mode)
        assert all(p["tie"] for p in r["pairs"])
        assert r["candidate_count"] == 8
        if mode == "ordered":
            assert r["ordered_tie"] and len(r["unmatched"]) == 1
            assert len({p["id1"] for p in r["pairs"]}) == len({p["id2"] for p in r["pairs"]}) == 4
        else:
            assert len(r["pairs"]) == 8 and not r["unmatched"]


def test_ordered_alignment_matches_exhaustive_single_row_gap_minimum():
    c = bicrystal("SC", "001", .83)
    cutoff = 1.1
    r = registry(c, 0, I, LINE, width=.1, length=4.4, translations=[[0, 0], [.17, 0]],
                 cutoff=cutoff, mode="ordered")
    a, b = np.arange(5), .17 + .83 * np.arange(6)
    assert r["site_counts"] == [len(a), len(b)]

    def minimum(i, j):
        if i == len(a) or j == len(b):
            return (len(a) + len(b) - i - j) * cutoff**2/2
        cost = min(minimum(i+1, j), minimum(i, j+1)) + cutoff**2/2
        if abs(a[i]-b[j]) <= cutoff:
            cost = min(cost, minimum(i+1, j+1) + (a[i]-b[j])**2)
        return cost

    cost = sum(p["distance"]**2 for p in r["pairs"]) + len(r["unmatched"]) * cutoff**2/2
    assert cost == pytest.approx(minimum(0, 0))
    for key in ("p1", "p2"):
        assert np.all(np.diff([p[key][0] for p in r["pairs"]]) > 0)


def test_unwrap_is_a_same_row_target_translation_with_no_cross_row_propagation():
    c = bicrystal("SC", "001", .91)
    r = registry(c, 0, I, LINE, length=15, width=1.1, cutoff=.6, mode="directed")
    target = bases(0, c)[1]
    by_row = {}
    for p in r["pairs"]:
        assert p["row1"] == p["row2"]
        k = np.asarray(p["branch"])
        assert k[0] * r["row_steps"][1][1] == k[1] * r["row_steps"][1][0]
        np.testing.assert_allclose([p["ut"], p["un"]], [p["dt"], p["dn"]] - target @ k)
        by_row.setdefault(p["row1"], []).append(p)
    assert set(by_row) == {-1, 0, 1}
    for row in by_row.values():
        assert row[0]["branch"] == [0, 0]
        assert gcd(*row[-1]["branch"]) == 1
        np.testing.assert_allclose(np.diff([p["ut"] for p in row]), .09, atol=1e-13)


def test_empty_small_band_and_closed_edges_across_tiles():
    r = registry(SC, 0, I, LINE, start=.2, length=.1, width=.02)
    assert not r["pairs"] and not r["unmatched"]
    assert len(registry_csv(r).splitlines()) == 1
    r = registry(SC, 0, I, LINE, start=-32, length=64, width=1., mode="ordered")
    assert r["site_counts"] == [65*3, 65*3]
    assert len(r["pairs"]) == 65*3
    assert all(p["distance"] == 0 for p in r["pairs"])
    assert r["band"] == [[-32, -1], [32, -1], [32, 1], [-32, 1]]


@pytest.mark.parametrize("args", [
    dict(start=10001), dict(length=0), dict(width=False), dict(cutoff=np.inf),
    dict(layer=-1), dict(layer=True), dict(mode="wrong"), dict(reference={"k1": [0, 0]}),
    dict(translations=[[0, 0], [0, np.nan]]),
])
def test_reject_invalid_settings(args):
    with pytest.raises(ValueError):
        registry(SC, 0, I, LINE, **args)


def test_dense_bands_and_candidate_graphs_stop_before_quadratic_work():
    with pytest.raises(GeometryLimitError):
        registry(bicrystal("FCC", "001", .001), 0, I, LINE)
    with pytest.raises(GeometryLimitError, match="dense"):
        registry(bicrystal("SC", "001", .1), 0, I, LINE, width=1., cutoff=5., length=20)
