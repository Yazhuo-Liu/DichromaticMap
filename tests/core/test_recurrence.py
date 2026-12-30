"""Independent lattice-distance oracles for one-dimensional GB recurrence."""

import csv
from io import StringIO
import json

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.boundary import boundary_options
from dichromatic_map.cells import bases
from dichromatic_map.completion import cell_completion_candidates
from dichromatic_map.crystal import GeometryLimitError, csl_angle_deg
from dichromatic_map.recurrence import recurrence, recurrence_csv, recurrence_curve_csv


IDENTITY = (np.eye(2), np.eye(2))
HORIZONTAL = [[0, 0], [1, 0]]


@pytest.mark.parametrize("lattice,period", [
    ("SC", np.sqrt(2)), ("FCC", 1 / np.sqrt(2)), ("BCC", np.sqrt(2)),
])
def test_110_layer_preserving_horizontal_repeats(lattice, period):
    # [-1 1 0] / 2 is an FCC translation. In BCC the half-step can
    # superpose projected columns only by moving to another axial phase.
    crystal = bicrystal(lattice, "110")
    result = recurrence(crystal, 0., IDENTITY, HORIZONTAL, 5 * period, 0.)
    expected = np.arange(1, 6) * period
    np.testing.assert_allclose([m["length"] for m in result["matches"]], expected, atol=1e-13)
    for count, match in enumerate(result["matches"], 1):
        assert (match["m"], match["n"]) == (count, count)
        assert [match["p1"], match["p2"]] == pytest.approx([period, period])
        assert match["label"].startswith(f"{count} ∶ {count} · ")
        assert "E ≈ 0" in match["label"]
        assert match["error"] < 1e-13
        for g, geometry in enumerate(crystal.geometries, 1):
            step = geometry.basis_half_indices @ match[f"k{g}"]
            assert step @ geometry.axis_indices == 0
            assert np.linalg.norm(step) / 2 == pytest.approx(match["length"])


def test_sigma9_period_and_cutoff_on_descending_tail():
    sigma9 = csl_angle_deg(4, 1, "110")
    result = recurrence(bicrystal(), sigma9, IDENTITY, HORIZONTAL, 9, 0)
    np.testing.assert_allclose([row["length"] for row in result["matches"]], [3, 6, 9])
    tail = recurrence(bicrystal("SC", "001"), 0, IDENTITY, HORIZONTAL, 1.91, .1)
    assert tail["error"][0] == 0
    assert tail["error"][-1] == pytest.approx(.09)
    assert [m["length"] for m in tail["matches"]] == [1.]


@pytest.mark.parametrize("axis", ["001", "100"])
def test_incommensurate_fcc_45_degree_12_to_17_approximation(axis):
    # Parallel [100]- and [110]-family rows have periods 1 and 1/sqrt(2).
    # Minimizing the WORSE residual puts L exactly halfway between repeats.
    phi = np.deg2rad(22.5)
    gb = [[0., 0.], [np.cos(phi), np.sin(phi)]]
    crystal = bicrystal("FCC", axis)
    result = recurrence(crystal, 45., IDENTITY, gb, 12.5, .011)
    row, = result["matches"]
    a, b = 12., 17 / np.sqrt(2)
    assert row["length"] == pytest.approx((a + b) / 2)
    assert row["length"] in result["lengths"]
    assert row["d1"] == pytest.approx((b - a) / 2)
    assert row["d2"] == pytest.approx((b - a) / 2)
    assert row["normal"] == pytest.approx(0, abs=1e-13)
    assert row["parallel"] == pytest.approx(a - b)
    assert row["misfit"] == pytest.approx(2 * (a - b) / (a + b))
    assert not recurrence(crystal, 45., IDENTITY, gb, 12.5, 0)["matches"]
    # Half-integer positions are Voronoi maxima of G1, never minima.
    wide = recurrence(crystal, 45., IDENTITY, gb, 12.5, .5)
    assert all(m["error"] < .5 - 1e-8 for m in wide["matches"])


def test_fcc_22_degree_111_and_331_pair_has_a_five_to_two_return():
    # [−1 1 2] in (1 −1 1) and [−1 1 6] in (3 −3 1) are both FCC
    # half-index translations. Independently construct the GB bisector.
    a = np.arctan2(2, np.sqrt(2)) + np.deg2rad(11)
    b = np.arctan2(6, np.sqrt(2)) - np.deg2rad(11)
    mid = (a + b) / 2
    gb = [[0., 0.], [np.cos(mid), np.sin(mid)]]
    result = recurrence(bicrystal(), 22., IDENTITY, gb)
    row = result["matches"][0]
    assert row["step1"] == "5 × a₁/2 [−1 1 2]"
    assert row["step2"] == "2 × a₂/2 [−1 1 6]"
    assert (row["m"], row["n"]) == (5, 2)
    assert row["label"].startswith("5 ∶ 2 · ")
    assert row["summary"].startswith("5 p₁ / (2 p₂)")
    assert result["matches"][1]["label"].startswith("10 ∶ 4 · ")
    r1, r2 = 5 * np.sqrt(6) / 2, 2 * np.sqrt(38) / 2
    np.testing.assert_allclose(row["v1"], r1 * np.array([np.cos(a), np.sin(a)]), atol=1e-13)
    np.testing.assert_allclose(row["v2"], r2 * np.array([np.cos(b), np.sin(b)]), atol=1e-13)
    # Equal distances to the two sites along the bisector:
    # 2 L (r2-r1) cos(gap/2) = r2²-r1².
    expected = (r1 + r2) / (2 * np.cos((b - a) / 2))
    assert row["length"] == pytest.approx(expected, abs=1e-12)
    assert row["error"] == pytest.approx(.0203450304861, abs=1e-12)
    assert row["misfit"] == pytest.approx(2 * (r1 - r2) / (r1 + r2), abs=1e-12)
    assert row["normal"] == pytest.approx(-(r1 + r2) * np.sin((b - a) / 2), abs=1e-12)


def test_two_to_five_edge_before_and_after_independent_mirror_completion():
    # Reverse the order of the two families. With G1 on {331} the counts
    # are 2:5. The in-plane translation lengths are NOT d331 and d111.
    crystal = bicrystal()
    options = boundary_options(crystal, 22., IDENTITY, "families", family1="331", family2="111")
    gb = [[0., 0.], options[0]["middle"]]
    raw = recurrence(crystal, 22., IDENTITY, gb, 7)["matches"][0]
    assert (raw["m"], raw["n"]) == (2, 5)
    assert raw["step1"] == "2 × a₁/2 [−1 1 −6]"
    assert raw["step2"] == "5 × a₂/2 [−1 1 −2]"
    assert raw["ratio"] == pytest.approx(2*np.sqrt(38)/(5*np.sqrt(6)))
    assert raw["separation"] == pytest.approx(.04069006097, abs=1e-9)
    assert raw["label"].startswith("2 ∶ 5 · ") and "≈ 0" not in raw["label"]

    # The 2:5 return is a first edge only. Supply the extra symmetry
    # constraint separately and query the resulting hypothetical fit.
    edge = np.array([[[0., 0.], raw[key]] for key in ("v1", "v2")])
    mirror = next(c for c in cell_completion_candidates(edge, 22.)
                  if c.description.startswith("Mirror at 0.000°"))
    assert mirror.atoms == (40, 40)
    assert mirror.fit is not None
    fit = mirror.fit
    fitted, = recurrence(crystal, 22., (fit.cell.f1, fit.cell.f2),
                         fit.vertices[0, :2], 7, 0)["matches"]
    assert fitted["label"].startswith("2 ∶ 5 · ") and "E ≈ 0" in fitted["label"]
    assert fitted["length"] == pytest.approx(6.143723401, abs=1e-8)
    assert fitted["ratio"] == pytest.approx(1.)
    assert fitted["separation"] < 1e-12
    assert [fitted[key] for key in ("step1", "step2")] == [raw["step1"], raw["step2"]]
    np.testing.assert_array_equal(mirror.vertices[:, :2], edge)


def test_transverse_mismatch_matters_even_if_parallel_projections_agree():
    result = recurrence(bicrystal(), 22., IDENTITY, HORIZONTAL)
    row = result["matches"][0]
    assert row["length"] == pytest.approx(5.0496156614668)
    assert row["parallel"] == pytest.approx(0., abs=1e-13)
    assert abs(row["normal"]) == pytest.approx(.07434168330526)
    assert row["ratio"] == pytest.approx(1)
    assert row["separation"] == pytest.approx(abs(row["normal"]))
    assert row["error"] == pytest.approx(abs(row["normal"]) / 2)
    assert not recurrence(bicrystal(), 22., IDENTITY, HORIZONTAL, 6., .03)["matches"]


def _all_sites(basis, length):
    # The origin is an admissible competitor, so no vector longer than
    # 2 L can be nearest. Use the entire enclosing integer square.
    bound = int(np.ceil(2 * length / np.linalg.svd(basis, compute_uv=False)[-1]))
    indices = np.mgrid[-bound:bound + 1, -bound:bound + 1].reshape(2, -1).T
    return indices @ basis.T


def _brute_minima(sites, t, length, tolerance):
    """All site pairs, using derivative bisection instead of envelope cuts."""
    def error(x):
        return max(np.min(np.linalg.norm(points - x * t, axis=1)) for points in sites)

    def possible(points):
        s = points @ t
        q = points @ [-t[1], t[0]]
        return points[(s > 0) & (s <= length + tolerance) & (abs(q) <= tolerance)]

    results = []
    for v in possible(sites[0]):
        for w in possible(sites[1]):
            if np.linalg.norm(v - w) > 2 * tolerance:
                continue
            lo, hi = sorted([v @ t, w @ t])
            for _ in range(55):
                middle = (lo + hi) / 2
                dv, dw = middle * t - v, middle * t - w
                gradient = (dv if dv @ dv > dw @ dw else dw) @ t
                if gradient > 0:
                    hi = middle
                else:
                    lo = middle
            x = (lo + hi) / 2
            value = error(x)
            if x <= length and value <= tolerance and value < min(error(x - 1e-6), error(x + 1e-6)):
                results.append(x)
    return sorted(results)


@pytest.mark.parametrize("crystal,angle,deformations", [
    (bicrystal("SC", "001"), 11.3, IDENTITY),
    (bicrystal("FCC", "110"), 22., IDENTITY),
    (bicrystal("BCC", "111"), 24.5, IDENTITY),
    (bicrystal(("FCC", "BCC"), ("110", "111"), 2.87 / 3.59), 24.73561,
     np.array([[[1, .36], [.07, 1.01]], [[.98, -.2], [0, 1]]])),
    (bicrystal("FCC", "1 -1 3"), 16.2, np.array([[[1, 2.2], [0, 1]], np.eye(2)])),
])
def test_curve_and_all_local_returns_match_exhaustive_oracle(crystal, angle, deformations):
    length, tolerance = 6.17, .49
    gb = np.array([[1., -4.], [2.7, -.2]])
    t = (gb[1] - gb[0]) / np.linalg.norm(gb[1] - gb[0])
    n = np.array([-t[1], t[0]])
    before = np.array(deformations)
    result = recurrence(crystal, angle, deformations, gb, length, tolerance)
    np.testing.assert_array_equal(deformations, before)
    np.testing.assert_allclose(result["tangent"], t)
    np.testing.assert_allclose(result["normal"], n)
    matrices = [f @ b for f, b in zip(deformations, bases(angle, crystal))]
    sites = [_all_sites(b, length) for b in matrices]
    x = np.asarray(result["lengths"])
    assert x[0] == 0 and x[-1] == length and np.all(np.diff(x) > 0)
    for g, points in enumerate(sites, 1):
        for index in np.linspace(0, len(x) - 1, 103, dtype=int):
            expected = np.min(np.linalg.norm(points - x[index] * t, axis=1))
            assert result[f"d{g}"][index] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_array_equal(result["error"], np.maximum(result["d1"], result["d2"]))
    expected = _brute_minima(sites, t, length, tolerance)
    np.testing.assert_allclose([m["length"] for m in result["matches"]], expected, atol=2e-12, rtol=0)
    for row in result["matches"]:
        assert row["length"] in x
        assert row["ratio"] == pytest.approx(row["m"]*row["p1"]/(row["n"]*row["p2"]))
        assert row["separation"] == pytest.approx(np.linalg.norm(np.subtract(row["v1"], row["v2"])))
        for g, basis in enumerate(matrices, 1):
            k = row[f"k{g}"]
            assert any(k)
            count = row["m" if g == 1 else "n"]
            assert np.gcd(*k) == count
            assert row[f"p{g}"] == pytest.approx(t @ basis @ (np.array(k)/count))
            v = basis @ k
            np.testing.assert_allclose(row[f"v{g}"], v, atol=1e-12)
            assert row[f"s{g}"] == pytest.approx(v @ t, abs=1e-12)
            assert row[f"q{g}"] == pytest.approx(v @ n, abs=1e-12)
            assert row[f"d{g}"] == pytest.approx(np.linalg.norm(v - row["length"] * t), abs=1e-12)


def test_reverse_line_preserves_lengths_and_relative_components_and_negates_steps():
    gb = [[2., -3.], [3., 2.]]
    forward, reverse = [recurrence(bicrystal(), 22, IDENTITY, line, 25, .28)
                        for line in (gb, gb[::-1])]
    assert len(forward["matches"]) == len(reverse["matches"]) > 0
    for a, b in zip(forward["matches"], reverse["matches"]):
        for key in ("length", "error", "parallel", "normal", "misfit",
                    "m", "n", "p1", "p2", "ratio", "separation"):
            assert a[key] == pytest.approx(b[key], abs=1e-12)
        for key in ("v1", "v2", "k1", "k2"):
            np.testing.assert_allclose(a[key], -np.array(b[key]), atol=1e-12)


def test_tied_bcc_layer_sites_choose_the_same_relative_normal_on_reversal():
    # In BCC [110], at sqrt(2)/2, the nearest same-layer sites have
    # q=±1/2. Reversing the trace should also reverse the chosen site.
    forward, reverse = [recurrence(bicrystal("BCC"), 0, IDENTITY, line, 1, .5)
                        for line in (HORIZONTAL, HORIZONTAL[::-1])]
    first, second = (r["matches"][0] for r in (forward, reverse))
    assert first["q1"] == second["q1"] == -.5
    np.testing.assert_array_equal(first["k1"], -np.array(second["k1"]))


def test_csv_matches_json_including_indices_and_fraction():
    result = recurrence(bicrystal("SC", "001", scale=.8), 0, IDENTITY, HORIZONTAL, 8, 0)
    rows = list(csv.DictReader(StringIO(recurrence_csv(json.loads(json.dumps(result, allow_nan=False))))))
    np.testing.assert_allclose([float(row["length"]) for row in rows], [4., 8.])
    for g, count in enumerate((4, 5), 1):
        indices = [int(rows[0][f"k{g}_{suffix}"]) for suffix in ("i", "j")]
        assert indices == result["matches"][0][f"k{g}"]
        assert np.linalg.norm(indices) == count
        assert rows[0][f"step{g}"] == result["matches"][0][f"step{g}"]
        assert rows[0][f"step{g}"].startswith(f"{count} × a")
        assert "/2" not in rows[0][f"step{g}"]
    assert [(r["m"], r["n"]) for r in rows] == [("4", "5"), ("8", "10")]
    for key in ("error", "d1", "d2", "parallel", "normal", "misfit",
                "p1", "p2", "ratio", "separation"):
        assert float(rows[0][key]) == result["matches"][0][key]


@pytest.mark.parametrize("kwargs", [
    dict(max_length=0), dict(max_length=np.inf), dict(max_length=1001),
    dict(max_length=True), dict(tolerance=False), dict(angle_deg=None),
    dict(tolerance=-.01), dict(tolerance=.51), dict(tolerance=np.nan),
    dict(boundary=[[0, 0]]), dict(boundary=[[1, 2], [1, 2]]),
    dict(boundary=[[0, 0], [np.inf, 0]]), dict(angle_deg=np.nan),
    dict(deformations=[np.eye(2), np.diag([1, -1])]),
])
def test_invalid_recurrence_request(kwargs):
    params = dict(crystal=bicrystal(), angle_deg=0, deformations=IDENTITY, boundary=HORIZONTAL)
    with pytest.raises(ValueError):
        recurrence(**{**params, **kwargs})


def test_oversized_scan_fails_without_returning_a_partial_list():
    with pytest.raises(GeometryLimitError, match="Reduce the maximum length"):
        recurrence(bicrystal(scale=.001), 0, IDENTITY, HORIZONTAL, 1000)


def test_zero_tolerance_survives_rounding_of_translated_endpoints():
    # Unit tangent of (1 -1 1) in [110]. All steps are sqrt(6)/2.
    start = np.array([400 / np.sqrt(2), 400])
    t = np.array([1., np.sqrt(2)]) / np.sqrt(3)
    rows = recurrence(bicrystal(), 0, IDENTITY, [start, start + t], 20, 0)["matches"]
    np.testing.assert_allclose([r["length"] for r in rows], np.arange(1, 17)*np.sqrt(6)/2)
    assert 0 < max(r["error"] for r in rows) < 1e-12
    # A genuine angle error far above the endpoint resolution still fails.
    assert not recurrence(bicrystal(), 0, IDENTITY, [start, start + t + [1e-9, 0]], 20, 0)["matches"]


def test_curve_export_keeps_unsampled_minima_even_without_accepted_matches():
    # The optimum is between regular samples and above the tolerance.
    result = recurrence(bicrystal(), 22, IDENTITY, HORIZONTAL, 8, 0)
    assert not result["matches"]
    data = np.genfromtxt(StringIO(recurrence_curve_csv(result)), delimiter=",", names=True)
    assert data.dtype.names == ("length", "d1", "d2", "error")
    np.testing.assert_array_equal(data["length"], result["lengths"])
    np.testing.assert_array_equal(data["error"], np.maximum(data["d1"], data["d2"]))
    first = recurrence(bicrystal(), 22, IDENTITY, HORIZONTAL, 8, .1)["matches"][0]
    i = np.searchsorted(data["length"], first["length"])
    assert data["length"][i] == first["length"]
    assert data["error"][i] == first["error"]
    assert data["error"][i] < min(data["error"][i-1], data["error"][i+1])
