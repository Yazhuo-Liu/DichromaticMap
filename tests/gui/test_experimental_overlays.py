"""The experimental switch affects annotations only, including after redraws."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from dichromatic_map.primary import primary_csv
from dichromatic_map.recurrence import recurrence_csv
from dichromatic_map.registry import registry_csv
from dichromatic_map.secondary import secondary_csv

pytestmark = pytest.mark.gui


def analyze(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    c = window.controls
    c.guide_check.click()
    c.gb_planes.mode.setCurrentIndex(c.gb_planes.mode.findData("families"))
    c.gb_planes.preview_button.click()
    c.gb_planes.apply_button.click()
    c.gb_periodicity_section.toggle.click()
    for panel in (c.gb_periodicity, c.registry, c.primary, c.secondary):
        panel.run.click()
    c.translation_select_button.click()
    gui.click_plot(window, [-1., -1.])
    gui.click_plot(window, [2., 1.])
    gui.settle(window)
    return window


def items(window):
    p = window.plot
    markers = window.controls.gb_periodicity.curve.markers
    assert markers
    return [*(item for pair in p.recurrence_items for item in pair), *p.symmetry_items,
            *p.registry_overlay.items, p.primary_overlay, *markers,
            p.translation_corner_item, p.translation_region_item, p.translation_region_fill]


def test_experimental_overlays_roundtrip_preserves_analysis_and_translation_selection(gui):
    window = analyze(gui)
    c, plot = window.controls, window.plot
    a = c.gb_periodicity
    gate = c.experimental_overlay_check
    assert gate.isChecked() and all(item.isVisible() for item in items(window))
    analyses = (a, c.registry, c.primary, c.secondary)
    writers = (recurrence_csv, registry_csv, primary_csv, secondary_csv)
    results = [panel.result for panel in analyses]
    tables = [write(result) for write, result in zip(writers, results)]
    selected = (a.selected_match(), a.symmetry.selected(), window._translation_selection)
    settings = window.session.settings()
    geometry = window._geometry_signature()
    corners = np.array(window._translation_corners)
    gate.click()
    gui.settle(window)
    assert all(not item.isVisible() for item in items(window))
    assert all(w.isChecked() for w in (a.show_vectors, a.symmetry.show_cell, c.registry.show_overlay, c.secondary.mark))
    assert plot.guide_item.isVisible() and plot.boundary_item.isVisible()
    assert a.curve.selected.isVisible() and a.curve.minima.isVisible() and a.curve.series["error"].isVisible()
    assert c.translation_region_button.isEnabled()
    assert window._translation_selection is selected[2]
    np.testing.assert_allclose(window._translation_corners, corners)
    gate.click()
    assert all(item.isVisible() for item in items(window))
    assert a.selected_match() is selected[0] and a.symmetry.selected() is selected[1]
    assert all(panel.result is result for panel, result in zip(analyses, results))
    assert tables == [write(panel.result) for panel, write in zip(analyses, writers)]
    assert window.session.settings() == settings and window._geometry_signature() == geometry


def test_hidden_overlays_follow_new_analysis_and_individual_choices(gui):
    window = analyze(gui)
    c, plot = window.controls, window.plot
    a = c.gb_periodicity
    gate = c.experimental_overlay_check
    gate.click()
    a.matches.setCurrentIndex(1)
    a.run.click()
    a.symmetry.candidates.setCurrentIndex(1)
    c.registry.run.click()
    c.registry.pairs.setCurrentIndex(1)
    c.primary.run.click()
    c.primary.planes.setCurrentIndex(1)
    c.secondary.run.click()
    c.rotation_spin.setValue(35.)
    a.fit.click()
    a.symmetry.fit.click()
    c.registry.fit.click()
    c.primary.fit.click()
    gui.settle(window)
    assert all(not item.isVisible() for item in items(window))
    assert all(not marker.label.isVisible() for marker in a.curve.markers)
    a.show_vectors.click()
    c.registry.show_overlay.click()
    c.primary.planes.setCurrentIndex(0)
    c.secondary.mark.click()
    gate.click()
    assert all(not item.isVisible() for pair in plot.recurrence_items for item in pair)
    assert all(not item.isVisible() for item in plot.registry_overlay.items)
    assert not plot.primary_overlay.isVisible() and not a.curve.markers
    assert plot.translation_region_fill.isVisible() and all(item.isVisible() for item in plot.symmetry_items)
    assert a.symmetry.candidates.currentIndex() == 1 and c.registry.pairs.currentIndex() == 1
    # Accepted vertices become a manual cell and must remain visible.
    a.symmetry.use.click()
    gui.settle(window)
    gate.click()
    assert plot.manual_annotation.isVisible() and plot.manual_vertex_item.isVisible()
    assert all(item.isVisible() for item in plot.manual_grain_cell_items)
    assert len(window.state.manual_vertices) == 4
    c.translation_clear_button.click()
    gate.click()
    assert not plot.translation_region_fill.isVisible() and not plot.translation_corner_item.isVisible()
    assert all(not item.isVisible() for item in plot.symmetry_items)


def test_hidden_translation_selection_keeps_real_atom_moves(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    c, plot = window.controls, window.plot
    c.experimental_overlay_check.click()
    c.translation_select_button.click()
    gui.click_plot(window, [-.4, -.4])
    window._preview_translation_corner([.4, .4])
    assert not plot.translation_corner_item.isVisible()
    assert not plot.translation_region_fill.isVisible() and not plot.translation_region_item.isVisible()
    gui.click_plot(window, [.4, .4])
    c.translation_dx_spin.setValue(.125)
    c.translation_region_button.click()
    gui.settle(window)
    grain = window.state.grains[0]
    origin = np.all(grain.half_indices == 0, axis=1)
    np.testing.assert_allclose(grain.positions[origin], [[.125, 0.]])
    for visible in (True, False):
        c.experimental_overlay_check.click()
        assert plot.translation_region_fill.isVisible() == visible
        assert window.state.grains[0] is grain
        np.testing.assert_allclose(grain.positions[origin], [[.125, 0.]])
