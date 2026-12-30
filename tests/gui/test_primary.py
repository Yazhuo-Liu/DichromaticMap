"""Finite plane overlays refer to the same GB return as the closure."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtWidgets

from dichromatic_map.primary import primary_csv

pytestmark = pytest.mark.gui


def primary_window(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    c = window.controls
    c.experimental_section.toggle.click()
    c.primary_section.toggle.click()
    c.gb_planes.mode.setCurrentIndex(c.gb_planes.mode.findData("families"))
    c.gb_planes.preview_button.click()
    c.gb_planes.apply_button.click()
    assert not c.primary.run.isEnabled()
    c.gb_periodicity.run.click()
    assert c.primary.run.isEnabled()
    return window


def test_primary_closure_crossing_counts_and_solutions(gui, tmp_path, monkeypatch):
    window = primary_window(gui)
    panel = window.controls.primary
    initial = window._geometry_signature()
    panel.run.click()
    overlay = window.plot.primary_overlay
    assert overlay.isVisible() and overlay.numbers
    result = panel.result
    assert result["length"] == pytest.approx(6.144069181)
    np.testing.assert_allclose(result["closure"], [1.5, -1.5, 1.])
    assert panel.solutions.count() > 1
    panel.solutions.setCurrentIndex(1)
    assert panel.details.toPlainText() == result["solutions"][1]["detail"]
    # The finite straight segment and the two exact lattice vectors are distinct.
    assert result["planes"][0]["counts"] == [-10, -8]
    assert result["planes"][0]["intersections"] == [10, 7]
    assert "10 / 7" in panel.hits.text()
    assert sum(line["extra"] for line in overlay.segments) == 3
    panel.planes.setCurrentIndex(3)
    assert overlay.segments == result["planes"][1]["segments"]
    panel.planes.setCurrentIndex(1)
    assert len(overlay.segments) == sum(len(g["segments"]) for g in result["planes"])
    window.controls.rotation_spin.setValue(51.)
    panel.fit.click()
    gui.settle(window)
    window.grab()  # Render all levels and their surplus-crossing markers.
    assert panel.result is result and window._geometry_signature() == initial
    panel.numbers.click()
    assert not overlay.numbers
    panel.planes.setCurrentIndex(0)
    assert not overlay.isVisible()
    path = tmp_path / "primary.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *_: (str(path), "CSV"))
    panel.export.click()
    assert path.read_bytes().decode("utf-8") == primary_csv(result)


def test_primary_invalidates_on_new_anchor_return_family_and_displacement(gui):
    window = primary_window(gui)
    panel = window.controls.primary
    panel.run.click()
    panel.anchor.setCurrentIndex(1)
    assert panel.result is None and not panel.export.isEnabled()
    panel.run.click()
    assert panel.result["anchor"] == 1
    panel.family.setText("0 0 0")
    panel.run.click()
    assert panel.result is None and panel.summary.text()
    panel.family.setText("3 3 1")
    panel.run.click()
    assert panel.result["planes"]
    periods = window.controls.gb_periodicity
    periods.matches.setCurrentIndex(1)
    assert panel.result is None and not window.plot.primary_overlay.isVisible()
    panel.run.click()
    assert panel.result["length"] == periods.selected_match()["length"]
    window._replace_displacements([[], [dict(bounds=None, delta=[.125, 0])]], "Shift G2")
    gui.settle(window)
    assert panel.result is None and not panel.run.isEnabled()
    assert not window.plot.primary_overlay.isVisible()
