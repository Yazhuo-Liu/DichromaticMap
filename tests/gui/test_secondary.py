"""Selected motifs drive the read-only phase model and E(L) markers."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtWidgets

from dichromatic_map.secondary import secondary_csv

pytestmark = pytest.mark.gui


def analyze(window, mode):
    c = window.controls
    c.experimental_section.toggle.click()
    c.secondary_section.toggle.click()
    c.gb_planes.mode.setCurrentIndex(c.gb_planes.mode.findData(mode))
    c.gb_planes.preview_button.click()
    c.gb_planes.apply_button.click()
    assert not c.secondary.run.isEnabled()
    c.gb_periodicity.run.click()
    c.secondary.run.click()
    return c.secondary


def test_fcc_projected_phase_plot_and_recurrence_markers(gui, tmp_path, monkeypatch):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22, lattice_constant=3.6)
    before = window._geometry_signature()
    panel = analyze(window, "families")
    gui.settle(window)
    periods = window.controls.gb_periodicity
    reference = periods.result
    result = panel.result
    assert result["counts"] == [5, 2]
    assert result["b"] == pytest.approx(np.sqrt(6)/8, abs=1e-9)
    spacing = result["spacing"]
    assert spacing == pytest.approx(46.386705)
    assert f"{spacing * .36:.7g} nm" in panel.scale.text()
    np.testing.assert_allclose([m.value() for m in periods.curve.markers],
                               [result["period"], spacing, 2*spacing, 3*spacing])
    panel.mark.click()
    assert not periods.curve.markers
    panel.mark.click()
    assert periods.result is reference and periods.matches.currentIndex() == 0
    chart = panel.chart
    wrapped = chart.series["wrapped"].getData()[1]
    assert np.isnan(wrapped).sum() == 3
    assert np.nanmax(np.abs(np.diff(wrapped))) < result["b"] / 2
    chart.checks["drift"].click()
    assert not chart.series["drift"].isVisible()
    window.findChild(QtWidgets.QScrollArea).ensureWidgetVisible(chart)
    gui.app.processEvents()
    graph = chart.graph
    point = graph.getViewBox().mapViewToScene(gui.QtCore.QPointF(75., 0.))
    gui.QtTest.mouseClick(graph.viewport(), gui.QtCore.Qt.LeftButton, gui.QtCore.Qt.NoModifier,
                          graph.mapFromScene(point))
    gui.app.processEvents()
    assert chart.cursor.value() == pytest.approx(75., abs=.5)
    chart.slider.setValue(chart.slider.maximum())
    assert chart.cursor.value() == 150 and "s = 150" in chart.readout.text()
    path = tmp_path / "phase.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *_: (str(path), "CSV"))
    panel.export.click()
    assert path.read_bytes().decode("utf-8") == secondary_csv(result)
    panel.mode.setCurrentIndex(panel.mode.findData("strict"))
    assert panel.result is None and not periods.curve.markers
    panel.phase0.setValue(-.25)
    panel.run.click()
    assert panel.result["spacing"] == pytest.approx(2*spacing)
    assert panel.result["phase"][0]["cycles"] == -.25
    assert panel.result["b"] == pytest.approx(2*result["b"])
    panel.anchor.setCurrentIndex(1)
    assert panel.result is None and not panel.export.isEnabled()
    panel.run.click()
    assert panel.result["period"] == pytest.approx(result["spans"][1])
    assert window._geometry_signature() == before
    periods.matches.setCurrentIndex(1)
    assert panel.result is None and not periods.curve.markers and chart.isHidden()
    panel.run.click()
    periods.tolerance.setValue(.2)
    assert panel.result is None and not panel.run.isEnabled() and not periods.curve.markers


def test_exact_return_has_no_beat_or_spurious_wrapping(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    window.controls.gb_periodicity.max_length.setValue(6)
    panel = analyze(window, "inclination")
    assert panel.result["spacing"] is None and not panel.scale.text()
    assert len(panel.periods.curve.markers) == 1
    chart = panel.chart
    for series in chart.series.values():
        s, y = series.getData()
        assert s[-1] == 6
        np.testing.assert_allclose(y, 0, atol=1e-14)
    chart.checks["drift"].click()
    chart.checks["wrapped"].click()
    window.controls.pick_gb_button.click()
    assert not panel.run.isEnabled() and not panel.periods.curve.markers
