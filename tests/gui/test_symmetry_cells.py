"""Automatic second edges are disposable overlays until explicitly accepted."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

pytestmark = pytest.mark.gui


def analyze(window, mode="families"):
    c = window.controls
    p = c.gb_planes
    p.mode.setCurrentIndex(p.mode.findData(mode))
    p.family1.setText("331")
    p.family2.setText("111")
    p.preview_button.click()
    p.apply_button.click()
    c.gb_periodicity_section.toggle.setChecked(True)
    c.gb_periodicity.run.click()
    assert c.gb_periodicity.selected_match() is not None
    return c.gb_periodicity.symmetry


def assert_outlines(window):
    panel = window.controls.gb_periodicity.symmetry
    for g, item in enumerate(window.plot.symmetry_items):
        assert item.isVisible()
        assert item.zValue() < window.plot.recurrence_items[0][0].zValue()
        corners = window.plot._to_view(panel.selected()["vertices"][g])
        np.testing.assert_allclose(np.array(item.getData()).T, np.vstack((corners, corners[0])))


def test_symmetry_preview_tracks_repeat_choice_view_cutoff_and_clear(gui, tmp_path):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    c = window.controls
    original = window._geometry_signature()
    panel = analyze(window)
    periods = c.gb_periodicity
    assert periods.matches.currentText().startswith("2 ∶ 5 ")
    assert panel.show_cell.isChecked() and panel.use.isEnabled()
    assert panel.candidates.count() >= 2
    assert panel.selected()["atoms"] == [40, 40]
    assert_outlines(window)
    first = panel.selected()
    panel.candidates.setCurrentIndex(1)
    assert panel.selected() is not first
    assert panel.summary.text() == panel.selected()["summary"]
    assert_outlines(window)
    panel.show_cell.click()
    assert all(not item.isVisible() for item in window.plot.symmetry_items)
    assert all(line.isVisible() for line, _ in window.plot.recurrence_items)
    c.rotation_spin.setValue(37)
    panel.fit.click()
    gui.settle(window)
    assert_outlines(window)
    corners = window.plot._to_view(panel.selected()["vertices"]).reshape(-1, 2)
    np.testing.assert_allclose(window.plot._view_geometry()[0], (corners.min(0) + corners.max(0))/2)
    window.state.grain_colors = ["#10b981", "#e11d48"]
    window._refresh_appearance()
    assert [item.opts["pen"].color().name() for item in window.plot.symmetry_items] == window.state.grain_colors
    assert not window.state.manual_vertices and window._geometry_signature() == original
    output = tmp_path / "preview.dmap"
    window.save_session(output)
    periods.matches.setCurrentIndex(1)
    assert panel.candidates.currentIndex() == 0
    assert_outlines(window)
    periods.matches.setCurrentIndex(0)
    c.local_distance_spin.setValue(.001)
    assert not panel.use.isEnabled()
    c.local_distance_spin.setValue(.1)
    assert panel.use.isEnabled()
    periods.tolerance.setValue(.2)
    assert panel.isHidden() and all(not item.isVisible() for item in window.plot.symmetry_items)
    periods.run.click()
    assert_outlines(window)
    window.load_session(output)
    gui.settle(window)
    assert not window.state.manual_vertices and panel.isHidden()
    assert all(not item.isVisible() for item in window.plot.symmetry_items)


def test_explicit_transfer_preserves_original_sites_and_near_toggle(gui, tmp_path):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    state, c = window.state, window.controls
    panel = analyze(window)
    before = window._geometry_signature()
    choice = panel.selected()
    panel.use.click()
    gui.settle(window)
    assert c.manual_section.isExpanded() and state.interaction_mode == "idle"
    assert not state.near_enabled and state.manual_strain_fit is None
    assert not c.manual_strain_button.isEnabled()
    c.manual_strain_button.click()
    assert state.manual_strain_fit is None
    assert "Near-CSL" in c.manual_strain_note.text()
    assert [v.source for v in state.manual_vertices] == choice["sources"]
    assert all(v.layers == (0, 0) for v in state.manual_vertices)
    np.testing.assert_allclose(window._manual_grain_polygons(), choice["vertices"])
    np.testing.assert_array_equal(state.manual_counts.half_open[:, 0], choice["atoms"])
    assert not panel.use.isEnabled() and "Clear" in panel.hint.text()
    assert all(not item.isVisible() for item in window.plot.symmetry_items)
    c.near_button.click()
    gui.settle(window)
    assert c.manual_strain_button.isEnabled()
    c.near_button.click()
    gui.settle(window)
    assert not c.manual_strain_button.isEnabled()
    np.testing.assert_array_equal(window._manual_grain_polygons(), choice["vertices"])
    c.near_button.click()
    gui.settle(window)
    assert window._geometry_signature() == before
    c.gb_periodicity.matches.setCurrentIndex(1)
    assert not panel.use.isEnabled()
    np.testing.assert_allclose(window._manual_grain_polygons(), choice["vertices"])
    c.gb_periodicity.matches.setCurrentIndex(0)
    output = tmp_path / "accepted.dmap"
    window.save_session(output)
    c.manual_clear_button.click()
    assert panel.use.isEnabled() and not state.manual_vertices
    window.load_session(output)
    gui.settle(window)
    np.testing.assert_allclose(window._manual_grain_polygons(), choice["vertices"])
    assert not window.controls.gb_periodicity.symmetry.isVisible()
    c.manual_strain_button.click()
    gui.settle(window)
    assert window.state.manual_strain_fit is not None
    c.manual_strain_button.click()
    gui.settle(window)
    np.testing.assert_allclose(window._manual_grain_polygons(), choice["vertices"])


def test_curve_selects_real_first_edges_and_shifted_cells_stay_preview_only(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    panel = analyze(window)
    periods = window.controls.gb_periodicity
    gui.settle(window)
    graph = periods.curve.graph
    window.controls.scroll.ensureWidgetVisible(graph)
    gui.app.processEvents()
    row = periods.result["matches"][1]
    point = graph.getViewBox().mapViewToScene(gui.QtCore.QPointF(row["length"], row["error"]))
    gui.QtTest.mouseClick(graph.viewport(), gui.QtCore.Qt.LeftButton, gui.QtCore.Qt.NoModifier,
                          graph.mapFromScene(point))
    gui.app.processEvents()
    assert periods.selected_match() is row
    vertices = np.asarray(panel.selected()["vertices"])
    np.testing.assert_allclose(vertices[:, 1] - vertices[:, 0], [row["v1"], row["v2"]])
    assert_outlines(window)
    window._replace_displacements([[], [dict(bounds=None, delta=[.02, 0.])]], "Shift G2")
    gui.settle(window)
    assert panel.isHidden() and not window.state.manual_vertices
    periods.run.click()
    np.testing.assert_allclose(panel.selected()["vertices"][1][0], [.02, 0.])
    assert panel.selected()["eligible"] and not panel.use.isEnabled()
    assert "reset moves" in panel.hint.text()
    assert_outlines(window)


def test_generic_axis_has_no_independent_symmetry_edge(gui):
    window = gui.window(lattice="SC", axis="1 2 3", angle_deg=0)
    panel = analyze(window, "inclination")
    assert not panel.result["candidates"] and panel.message.text()
    assert not panel.use.isEnabled() and not panel.candidates.isVisible()
    assert all(not item.isVisible() for item in window.plot.symmetry_items)
