"""Layer-preserving returns use the model GB, independent of view transforms."""

import csv

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtWidgets

pytestmark = pytest.mark.gui


def horizontal(window):
    panel = window.controls.gb_planes
    panel.mode.setCurrentIndex(panel.mode.findData("inclination"))
    panel.preview_button.click()
    panel.apply_button.click()
    window.controls.gb_periodicity_section.toggle.setChecked(True)
    return window.controls.gb_periodicity


def test_experimental_sections_reveal_and_share_actual_step_counts(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    controls = window.controls
    experimental = controls.experimental_section
    layout = experimental.content_layout
    assert not experimental.isExpanded()
    assert controls.experimental_overlay_check.isChecked()
    assert [layout.itemAt(i).widget() for i in range(layout.count())] == [
        controls.experimental_overlay_check, controls.gb_periodicity_section,
        controls.registry_section, controls.primary_section,
        controls.secondary_section, controls.translation_section,
    ]
    controls.translation_section.toggle.setChecked(True)
    assert experimental.isExpanded() and controls.translation_select_button.isVisible()
    experimental.toggle.click()
    controls.gb_periodicity_section.toggle.setChecked(True)
    assert experimental.isExpanded() and controls.gb_periodicity.run.isVisible()
    planes = controls.gb_planes
    planes.mode.setCurrentIndex(planes.mode.findData("families"))
    planes.preview_button.click()
    planes.apply_button.click()
    panel = controls.gb_periodicity
    panel.run.click()
    gui.settle(window)
    assert "G1 ∶ G2 step counts" in panel.match_label.text()
    rows = panel.result["matches"]
    assert rows[0]["label"].startswith("5 ∶ 2 ")
    assert any((r["m"], r["n"]) == (78, 31) for r in rows)
    for i, row in enumerate(rows):
        panel.matches.setCurrentIndex(i)
        assert panel.matches.currentText() == row["label"]
        assert panel.details.toPlainText() == row["summary"]
        for label in (controls.registry.reference_hint, controls.primary.reference, controls.secondary.reference):
            assert row["label"] in label.text()


def test_sigma9_returns_overlay_fit_and_csv(gui, tmp_path, monkeypatch):
    window = gui.window(lattice="FCC", axis="110")
    assert not window.controls.gb_periodicity.run.isEnabled()
    panel = horizontal(window)
    panel.max_length.setValue(9.)
    panel.tolerance.setValue(0.)
    panel.run.click()
    gui.settle(window)
    assert panel.matches.count() == 3
    assert panel.export.isEnabled()
    panel.matches.setCurrentIndex(1)
    panel.fit.click()
    gui.settle(window)
    np.testing.assert_allclose(panel._points()[1:], [[6, 0]] * 3, atol=1e-12)
    np.testing.assert_allclose(window.plot._view_geometry()[0], [3., 0.], atol=1e-12)
    assert "Misfit" in panel.details.toPlainText()
    result = panel.result
    window.controls.rotation_spin.setValue(45)
    gui.settle(window)
    assert panel.result is result
    for line, end in window.plot.recurrence_items:
        assert line.isVisible() and end.isVisible()
        np.testing.assert_allclose(np.array(line.getData())[:, 1], [3*np.sqrt(2)] * 2, atol=1e-12)
    panel.show_vectors.click()
    assert all(not line.isVisible() for line, _ in window.plot.recurrence_items)
    path = tmp_path / "gb.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *_: (str(path), "CSV"))
    panel.export.click()
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_allclose([float(row["length"]) for row in rows], [3., 6., 9.])
    assert all(float(row["error"]) < 1e-12 for row in rows)
    path = tmp_path / "limits.dmap"
    window.save_session(path)
    panel.max_length.setValue(40)
    assert not panel.export.isEnabled()
    assert panel.result is None
    window.load_session(path)
    gui.settle(window)
    assert panel.max_length.value() == 9
    assert panel.tolerance.value() == 0
    assert panel.run.isEnabled() and not panel.export.isEnabled()


def test_22_degree_residuals_overlay_and_regional_move_invalidation(gui, tmp_path, monkeypatch):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    panel = horizontal(window)
    panel.max_length.setValue(6)
    panel.tolerance.setValue(.03)
    panel.run.click()
    assert panel.result["matches"] == []
    assert "No qualifying" in panel.status.text()
    assert not panel.curve.isHidden()
    assert not panel.curve.focus.isEnabled()
    assert not panel.export.isEnabled()
    path = tmp_path / "curve.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *_: (str(path), "CSV"))
    panel.curve.export.click()
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for key in ("length", "d1", "d2", "error"):
        expected = panel.result["lengths" if key == "length" else key]
        np.testing.assert_allclose([float(row[key]) for row in rows], expected)
    panel.tolerance.setValue(.1)
    assert panel.curve.isHidden()
    panel.run.click()
    assert panel.matches.count() >= 1
    row = panel.result["matches"][0]
    assert row["length"] == pytest.approx(5.0496156614668)
    assert row["error"] == pytest.approx(abs(row["normal"]) / 2)
    for (line, _), key in zip(window.plot.recurrence_items[1:], ("v1", "v2")):
        np.testing.assert_allclose(np.array(line.getData())[:, 1], row[key])
    window._replace_displacements([[dict(bounds=[-1, 1, -1, 1], delta=[.1, .1])], []], "Test shift")
    gui.settle(window)
    assert not panel.run.isEnabled()
    assert "rectangular" in panel.status.text()
    assert panel.result is None
    assert panel.curve.isHidden()
    assert all(not line.isVisible() for line, _ in window.plot.recurrence_items)
    window._reset_translations()
    gui.settle(window)
    assert panel.run.isEnabled()
    panel.run.click()
    window.controls.pick_gb_button.click()
    assert panel.result is None
    assert not panel.run.isEnabled()


def test_curve_selection_zoom_and_series_visibility(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    panel = horizontal(window)
    panel.max_length.setValue(12)
    panel.tolerance.setValue(0)
    panel.run.click()
    gui.settle(window)
    curve = panel.curve
    graph = curve.graph
    window.findChild(QtWidgets.QScrollArea).ensureWidgetVisible(curve)
    gui.app.processEvents()
    overview = graph.viewRange()[0]
    assert panel.matches.count() == 12
    lengths, errors = curve.series["error"].getData()
    np.testing.assert_allclose(lengths, panel.result["lengths"])
    np.testing.assert_allclose(errors, np.maximum(panel.result["d1"], panel.result["d2"]))
    # A real chart click selects an analytic minimum and updates the plot overlay.
    scene_point = graph.getViewBox().mapViewToScene(gui.QtCore.QPointF(6., 0.))
    pixel = graph.mapFromScene(scene_point)
    assert graph.viewport().rect().contains(pixel)
    gui.QtTest.mouseClick(graph.viewport(), gui.QtCore.Qt.LeftButton, gui.QtCore.Qt.NoModifier, pixel)
    gui.app.processEvents()
    assert panel.matches.currentIndex() == 5
    np.testing.assert_allclose(curve.selected.getData()[0], [6])
    np.testing.assert_allclose(panel._points()[1:], [[6, 0]] * 3, atol=1e-12)
    curve.focus.click()
    low, high = graph.viewRange()[0]
    assert overview[0] < low < 6 < high < overview[1]
    panel.matches.setCurrentIndex(11)
    low, high = graph.viewRange()[0]
    assert low < 12 < high
    np.testing.assert_allclose(curve.selected.getData()[0], [12])
    curve.reset.click()
    np.testing.assert_allclose(graph.viewRange()[0], overview)
    curve.checks["d1"].click()
    assert not curve.series["d1"].isVisible() and curve.series["error"].isVisible()
    assert panel.matches.currentIndex() == 11
    assert panel.max_length.value() == 12
