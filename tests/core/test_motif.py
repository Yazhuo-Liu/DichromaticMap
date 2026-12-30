"""Independent reference-frame checks for GB closure and plane budgets."""

import csv
from io import StringIO
import json

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.boundary import boundary_options
from dichromatic_map.primary import primary, primary_csv
from dichromatic_map.recurrence import recurrence


def example():
    c = bicrystal()
    f = np.stack([np.eye(2)] * 2)
    v = boundary_options(c, 22, f, 'families', family1='111', family2='331')[0]['middle']
    args = (c, 22, f, np.array([[0., 0.], v]))
    return (*args, recurrence(*args)['matches'][0])


def test_four_and_two_are_fluxes_not_core_counts():
    args = example()
    c, angle, f, gb, row = args
    before = f.copy(), gb.copy(), json.dumps(row)
    report = primary(*args)
    json.dumps(report, allow_nan=False)
    assert [p['counts'] for p in report['planes']] == [[-10, -8], [0, 4]]
    assert [p['net'] for p in report['planes']] == [2, 4]
    # The GB path ends at L t, not at v2. The last G2 planes are beyond L.
    assert [p['intersections'] for p in report['planes']] == [[10, 7], [0, 3]]
    np.testing.assert_equal(report['closure'], [1.5, -1.5, 1.])
    n = np.array([-gb[1, 1], gb[1, 0]])
    ex, ey = np.array([-1, 1, 0])/np.sqrt(2), np.array([0, 0, 1])
    frank = 2 * row['length'] * np.sin(np.deg2rad(angle/2)) * (n[0]*ex + n[1]*ey)
    np.testing.assert_allclose(report['frank_bilby'], frank, atol=1e-13)
    assert np.linalg.norm(report['residual']) <= 2*row['error']
    splits = [{tuple(t['half']): t['count'] for t in sol['terms']} for sol in report['solutions']]
    assert {(1, -1, 0): 4, (0, 1, 1): 1, (-1, 0, 1): 1} in splits
    assert sorted(sum(sol.values()) for sol in splits) == [4, 5, 5, 6]
    for sol in splits:
        np.testing.assert_equal(sum(np.array(vec)*count for vec, count in sol.items()), [3, -3, 2])
    # A change of anchor can change possible decompositions, never total content.
    other = primary(*args, anchor=1)
    assert other['anchor_plane'] == [3, -3, 1]
    assert other['closure'] == report['closure']
    assert other['frank_bilby'] == report['frank_bilby']
    np.testing.assert_array_equal(before[0], f)
    np.testing.assert_array_equal(before[1], gb)
    assert json.dumps(row) == before[2]


def test_covector_pullback_and_fb_under_asymmetric_shear():
    c = bicrystal('BCC', '111')
    f = np.array([[[1., .22], [0., .94]], [[.97, -.08], [.13, 1.]]])
    gb = np.array([[.2, .9], [1.2, 1.5]])
    args = (c, 25, f, gb)
    scan = recurrence(*args, max_length=20, tolerance=.49)
    row = scan['matches'][0]
    shift = np.array([[.3, -.2], [.19, .09]])
    result = primary(*args, row, family='110', translations=shift)
    inv = []
    for i, deg in enumerate((12.5, -12.5)):
        theta = np.deg2rad(deg)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        inv.append(c.geometries[i].frame[:, :2] @ rotation.T @ np.linalg.inv(f[i]))
    np.testing.assert_allclose(result["frank_bilby"],
                               (inv[1]-inv[0]) @ scan["tangent"] * row["length"], atol=1e-12)
    for p in result["planes"]:
        for item in p["segments"]:
            i = item["grain"]
            coords = (np.asarray(item['ends']) - shift[i]) @ inv[i].T
            np.testing.assert_allclose(coords @ p["hkl"], item["index"], atol=1e-11)
    rev = (*args[:-1], gb[::-1])
    other = primary(*rev, recurrence(*rev, 20, .49)["matches"][0], family='110')
    for name in ("frank_bilby", "closure"):
        np.testing.assert_allclose(other[name], -np.array(result[name]), atol=1e-12)


def test_primary_csv_retains_full_precision_and_decomposition_ids():
    result = primary(*example())
    rows = list(csv.DictReader(StringIO(primary_csv(result))))
    assert all(None not in r and None not in r.values() for r in rows)
    raw = next(row for row in rows if row['record'] == 'frank_bilby')
    assert [float(raw[i]) for i in 'xyz'] == result['frank_bilby']
    terms = [r for r in rows if r['record'] == 'candidate']
    for i in range(1, len(result['solutions'])+1):
        summed = sum(int(r['count']) * np.array([float(r[axis]) for axis in 'xyz'])
                     for r in terms if int(r['solution']) == i)
        np.testing.assert_allclose(summed, result['closure'])


def test_reject_stale_reference_or_nonuniform_lattice():
    c, angle, f, gb, row = example()
    for changes in [dict(angle_deg=23.), dict(boundary=gb[::-1]), dict(anchor=True),
                    dict(grain_displacements=[[dict(bounds=[0, 1, 0, 1], delta=[.1, 0])], []]),
                    dict(reference=None), dict(reference=dict(row, k2=[0, 0])),
                    dict(reference=dict(row, length=float('nan')))]:
        settings = dict(crystal=c, angle_deg=angle, deformations=f, boundary=gb, reference=row)
        with pytest.raises(ValueError):
            primary(**(settings | changes))
