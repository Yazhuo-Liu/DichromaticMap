"""Direct phase-frequency and in-plane step checks independent of a plotted return."""

import csv
from io import StringIO
import json
from math import sqrt

import numpy as np
import pytest

from dichromatic_map import bicrystal
from dichromatic_map.recurrence import recurrence
from dichromatic_map.secondary import secondary, secondary_csv


I = np.stack([np.eye(2)]*2)


def case():
    # In [110], (h -h l) has trace slope sqrt(2)h/l. Opposite grain
    # rotations cancel when computing the bisector.
    phi = (np.arctan(sqrt(2)) + np.arctan(3*sqrt(2))) / 2
    args = (bicrystal(), 22., I.copy(), np.array([[0., 0.], [np.cos(phi), np.sin(phi)]]))
    return args, recurrence(*args)['matches']


def test_bisector_rational_reference_and_half_height_witness():
    args, matches = case()
    saved = json.dumps(matches)
    f, gb = args[2].copy(), args[3].copy()
    report = secondary(*args, matches[0])
    assert report['counts'] == [5, 2]
    half_gap = (np.arctan(2*sqrt(2)/7) - np.deg2rad(22.)) / 2
    p, q = np.sqrt([6., 38.]) * np.cos(half_gap) / 2
    assert report['period'] == pytest.approx(5*p, abs=1e-12)
    assert report['b'] == pytest.approx(p/4, abs=1e-12)
    assert report['direction'] == [-1, 1, 2]
    assert report['fraction'] == '1/8'
    assert report['height'] == pytest.approx(sqrt(2)/4)
    assert report['witness'] == ['3/2', '1/2']
    assert report['factor'] == 20
    assert report['rate'] == pytest.approx(4/p - 10/q, abs=1e-13)
    assert report['spacing'] == pytest.approx(46.38670506239, abs=1e-9)
    np.testing.assert_allclose([v['length'] for v in report['markers']],
                               [5*p, *[report['spacing']*j for j in (1, 2, 3)]])
    assert report['delta_n'] == pytest.approx(matches[0]['normal'], abs=1e-13)
    strict = secondary(*args, matches[0], mode="strict")
    assert strict['height'] == 0 and strict['fraction'] == '1/4'
    assert strict['spacing'] == 2*report['spacing']
    assert strict['b'] == 2*report['b']
    assert json.dumps(matches) == saved
    np.testing.assert_array_equal(args[2], f)
    np.testing.assert_array_equal(args[3], gb)
    json.dumps(report, allow_nan=False)


def test_nonprimitive_multiple_and_anchor_change_never_rescale_real_lattices():
    args, matches = case()
    one = secondary(*args, matches[0])
    twice = secondary(*args, matches[1])
    assert twice['multiple'] == 2 and twice['counts'] == [5, 2]
    for key in ('b', 'rate', 'period', 'spacing', 'delta_t'):
        assert twice[key] == pytest.approx(one[key])
    second = secondary(*args, matches[0], anchor=1)
    assert second['direction'] == [-1, 1, 6] and second['fraction'] == '1/20'
    assert second['period'] == pytest.approx(matches[0]['s2'])
    assert second['period'] != one['period']
    assert second['spacing'] == one['spacing']
    other = secondary(*args, min(matches, key=lambda row: row['error']))
    assert other['counts'] == [78, 31] and other['factor'] == 2*78*31
    assert other['spacing'] != one['spacing']


@pytest.mark.parametrize('lattice,axis', [('SC','100'), ('FCC','110'), ('BCC','111')])
def test_commensurate_translation_has_no_beat_or_false_core(lattice, axis):
    args = bicrystal(lattice, axis), 0., I, [[0.,0.],[1.,0.]]
    ref = recurrence(*args, 10, 0)['matches'][0]
    result = secondary(*args, ref, phase0=-.25)
    assert result['spacing'] is None and result['rate'] == 0
    assert result['strict_b'] == result['relative_b']
    assert all(mark['label'] == 'λ' for mark in result['markers'])
    assert all(x['wrapped'] == x['drift'] == -.25*result['b'] for x in result['phase'])
    json.dumps(result, allow_nan=False)


def test_fcc_45deg_incommensurate_and_one_dimensional_reference():
    phi = np.deg2rad(22.5)
    args = bicrystal("FCC", "001"), 45, I, [[0., 0.], [np.cos(phi), np.sin(phi)]]
    ref, = recurrence(*args, 12.5, .011)['matches']
    result = secondary(*args, ref, mode="strict", phase0=.2, max_length=33.)
    assert result['counts'] == [12, 17]
    assert result['b'] == pytest.approx(1/17)
    assert result['rate'] == pytest.approx(17-12*sqrt(2))
    assert result['phase'][-1]['s'] == 33.
    for point in result['phase']:
        cycles = .2 + point['s']*(17-12*sqrt(2))
        assert point['cycles'] == pytest.approx(cycles, abs=1e-11)
        assert point['drift'] == pytest.approx(cycles/17, abs=1e-11)
        assert -.5/17 <= point['wrapped'] < .5/17
    rows = list(csv.DictReader(StringIO(secondary_csv(result))))
    assert len(rows) == len(result['phase'])
    assert float(rows[-1]['wrapped']) == result['phase'][-1]['wrapped']
    assert rows[-1]['m'] == '12' and rows[-1]['n'] == '17'


def test_heterophase_scaling_and_noncommensurate_axial_period():
    args = bicrystal('SC','001', .8), 0., I, [[0.,0.],[1.,0.]]
    ref = recurrence(*args, 5, 0)['matches'][0]
    result = secondary(*args, ref)
    assert result['counts'] == [4, 5]
    assert result['period'] == pytest.approx(4)
    assert result['b'] == pytest.approx(.2)
    assert result['spacing'] is None
    # A common in-plane direction alone cannot establish an axial repeat.
    args = bicrystal(('SC','BCC'),('100','110')), 0., I, [[0.,0.],[0.,1.]]
    ref = recurrence(*args, 5, 0)['matches'][0]
    result = secondary(*args, ref)
    assert result['height_steps'] == [0, 0] and result['axial_note']
    assert result['relative_b'] == result['strict_b']


@pytest.mark.parametrize('options', [dict(mode='free'), dict(phase0=np.nan), dict(max_length=0),
                                     dict(anchor=-1), dict(phase0=11), dict(max_length=True)])
def test_invalid_reference_options(options):
    args, matches = case()
    with pytest.raises(ValueError):
        secondary(*args, matches[0], **options)
