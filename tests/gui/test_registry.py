"""Registry is measured on real layers and independent of viewport filters."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtWidgets

from dichromatic_map.registry import registry_csv

pytestmark = pytest.mark.gui


def strip(window, mode="inclination"):
    controls = window.controls
    assert not controls.experimental_section.isExpanded()
    controls.experimental_section.toggle.click()
    controls.registry_section.toggle.click()
    assert not controls.registry.run.isEnabled()
    boundary = controls.gb_planes
    boundary.mode.setCurrentIndex(boundary.mode.findData(mode))
    boundary.preview_button.click()
    boundary.apply_button.click()
    assert controls.registry.run.isEnabled()
    return controls.registry


def test_disregistry_profile_uses_shifted_sites_and_signed_arrow(gui, tmp_path, monkeypatch):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    panel = strip(window)
    panel.length.setValue(3.5)
    panel.half_width.setValue(.1)
    panel.cutoff.setValue(.15)
    panel.run.click()
    assert panel.pairs.count() == 4
    overlay = window.plot.registry_overlay
    assert len(overlay.coincident.getData()[0]) == 4
    window._replace_displacements([[], [dict(bounds=None, delta=[.125, 0.])]], "Shift G2")
    gui.settle(window)
    assert panel.result is None and not overlay.band.isVisible()
    original = window._geometry_signature()
    panel.run.click()
    gui.settle(window)
    assert panel.pairs.count() == 4
    chart = panel.chart
    s, dt = chart.series["dt"].getData()
    np.testing.assert_allclose(s, np.arange(4) + .0625)
    np.testing.assert_allclose(dt, -.125)
    # Each link starts on G2 and ends on G1, including after view rotation.
    np.testing.assert_allclose(np.array(overlay.arrows.getData())[:, :2], [[.125, 0], [0, 0]], atol=1e-12)
    chart.unwrapped.click()
    np.testing.assert_allclose(chart.series["dt"].getData()[1], [row["ut"] for row in panel.result["pairs"]])
    window.findChild(QtWidgets.QScrollArea).ensureWidgetVisible(chart)
    gui.app.processEvents()
    graph = chart.graph
    point = graph.getViewBox().mapViewToScene(gui.QtCore.QPointF(s[2], .125))
    gui.QtTest.mouseClick(graph.viewport(), gui.QtCore.Qt.LeftButton, gui.QtCore.Qt.NoModifier,
                          graph.mapFromScene(point))
    gui.app.processEvents()
    assert panel.pairs.currentIndex() == 2
    assert panel.result["pairs"][2]["id2"] in panel.details.toPlainText()
    path = tmp_path / "registry.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *_: (str(path), "CSV"))
    panel.export.click()
    assert path.read_bytes().decode("utf-8") == registry_csv(panel.result)
    result = panel.result
    window.controls.rotation_spin.setValue(90)
    panel.fit.click()
    window.controls.first_bicrystal_button.click()
    gui.settle(window)
    assert panel.result is result and window._geometry_signature() == original
    np.testing.assert_allclose(np.array(overlay.arrows.getData())[:, :2], [[0, 0], [.125, 0]], atol=1e-12)
    np.testing.assert_allclose(window.plot._view_geometry()[0], [0, 1.75], atol=1e-12)
    panel.show_overlay.click()
    assert all(not item.isVisible() for item in overlay.items)
    panel.show_overlay.click()
    panel.cutoff.setValue(.1)
    assert not panel.export.isEnabled()
    panel.run.click()
    assert not panel.result["pairs"] and len(panel.result["unmatched"]) == 8
    assert panel.chart.isHidden() and not overlay.selected.isVisible()
    assert len(overlay.unmatched.getData()[0]) == 8


def test_fcc_registry_filters_layers_and_follows_selected_reference(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    panel = strip(window, "families")
    assert not panel.reference.isEnabled()
    assert panel.layer.count() == 3
    panel.mode.setCurrentIndex(panel.mode.findData("directed"))
    panel.layer.setCurrentIndex(2)
    panel.run.click()
    assert panel.result["pairs"]
    assert all(m["layer"] == m["layer2"] == 1 for m in panel.result["pairs"])
    before = panel.result
    periods = window.controls.gb_periodicity
    periods.run.click()
    assert panel.result is before and panel.reference.isEnabled()
    panel.reference.click()
    panel.mode.setCurrentIndex(panel.mode.findData("ordered"))
    panel.layer.setCurrentIndex(0)
    assert panel.result is None
    panel.run.click()
    ref = periods.selected_match()
    np.testing.assert_allclose(panel.result["reference_delta"], [ref["parallel"], ref["normal"]], atol=1e-12)
    assert panel.result["pairs"]
    periods.matches.setCurrentIndex(1)
    assert panel.result is None and not panel.export.isEnabled()
    panel.run.click()
    assert panel.result is not None
    periods.max_length.setValue(90)
    assert panel.result is None and not panel.reference.isEnabled()
    panel.run.click()
    assert panel.result is not None
    window.controls.pick_gb_button.click()
    assert panel.result is None and not panel.run.isEnabled()
    assert all(not item.isVisible() for item in window.plot.registry_overlay.items)
