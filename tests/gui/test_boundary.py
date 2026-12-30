"""GB definition, plane indexing and overlays keep the underlying crystal fixed."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

pytestmark = pytest.mark.gui


def set_mode(window, mode):
    window.controls.gb_planes_section.toggle.setChecked(True)
    panel = window.controls.gb_planes
    panel.mode.setCurrentIndex(panel.mode.findData(mode))
    return panel


def inclination(points):
    x, y = np.subtract(points[1], points[0])
    return np.degrees(np.arctan2(y, x)) % 180


def test_explicit_family_pair_preview_and_application(gui, tmp_path):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    panel = set_mode(window, "families")
    state = window.state
    original = list(state.grains)
    panel.preview_button.click()
    assert panel.solutions.count() == 4
    assert not state.selected_points
    assert len(window.plot.guide_item.boundary_traces) == 3
    first = np.degrees(np.arctan(np.sqrt(2))) + 11
    second = np.degrees(np.arctan(3 * np.sqrt(2))) - 11
    assert panel.options[0]["gap"] == pytest.approx(second - first)
    panel.solutions.setCurrentIndex(1)
    assert len(window.plot.guide_item.traces) == 3
    panel.solutions.setCurrentIndex(0)
    panel.apply_button.click()
    gui.settle(window)
    assert inclination(state.selected_points) == pytest.approx((first + second) / 2)
    assert panel.result and not panel.summary.isHidden()
    assert not window.controls.gb_region_widget.isHidden()
    assert window.controls.guide_align_combo.currentText() == "GB"
    assert all(a is b for a, b in zip(original, state.grains))
    assert state.angle_deg == 22 and state.display_rotation_deg == 0
    np.testing.assert_array_equal(state.deformations, [np.eye(2)] * 2)
    assert panel.solutions.count() == 4
    assert not window.plot.guide_item.boundary_traces
    for side, expected in [(1, first), (2, second)]:
        panel.follows.setCurrentIndex(side)
        _, label, direction = window.plot.guide_item.boundary_traces[-1]
        assert label == "GB preview"
        assert inclination([[0., 0.], direction]) == pytest.approx(expected)
        panel.apply_button.click()
        assert inclination(state.selected_points) == pytest.approx(expected)
    panel.hmax.setValue(6)
    before = np.array(state.selected_points)
    path = tmp_path / "boundary.dmap"
    window.save_session(path)
    restored = gui.window(lattice="SC", axis="111")
    restored.load_session(path)
    gui.settle(restored)
    np.testing.assert_allclose(restored.state.selected_points, before)
    assert restored.controls.gb_planes.hmax.value() == 6
    assert restored.controls.gb_planes.summary.text() == panel.summary.text()


def test_pick_and_inclination_at_existing_b1_refresh_sides_and_alternative_traces(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    controls = window.controls
    controls.pick_gb_button.click()
    gui.click_plot(window, [1., 0.])
    gui.click_plot(window, [2., 0.])
    panel = controls.gb_planes
    assert panel.result is not None
    assert not panel.summary.isHidden()
    controls.first_bicrystal_button.click()
    before = window.state.visible_atom_masks[0].copy()
    panel.trace_selectors[0].setCurrentIndex(2)
    panel.trace_selectors[1].setCurrentIndex(1)
    assert len(window.plot.guide_item.traces) == 2
    controls.rotation_spin.setValue(-33)
    gui.settle(window)
    anchor = window.plot._to_view([1., 0.])
    for _, _, ends in window.plot.guide_item.traces:
        offset = anchor - ends[0]
        direction = ends[1] - ends[0]
        assert abs(offset[0] * direction[1] - offset[1] * direction[0]) < 1e-10
    set_mode(window, "inclination")
    panel.inclination.setValue(57.123456)
    panel.preview_button.click()
    assert inclination(window.state.selected_points) == 0
    panel.apply_button.click()
    gui.settle(window)
    assert inclination(window.state.selected_points) == pytest.approx(57.123456)
    np.testing.assert_allclose(window.state.selected_points[0], [1., 0.])
    assert window._region_states() == (True, False, False, True)
    assert not np.array_equal(window.state.visible_atom_masks[0], before)
    assert not window.plot.guide_item.boundary_traces
    controls.pick_gb_button.click()
    assert panel.result is None
    assert panel.summary.isHidden()


def test_signed_plane_rejects_wrong_zone_and_invalidates_after_angle_edit(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    panel = set_mode(window, "plane")
    panel.grain.setCurrentIndex(1)
    panel.plane.setText("1 1 1")
    panel.preview_button.click()
    assert panel.message.text()
    assert not panel.apply_button.isEnabled()
    assert not window.state.selected_points
    panel.plane.setText("1 -1 1")
    panel.preview_button.click()
    panel.apply_button.click()
    before = np.array(window.state.selected_points)
    assert inclination(before) == pytest.approx(np.degrees(np.arctan(np.sqrt(2))) - 11)
    panel.preview_button.click()
    assert panel.apply_button.isEnabled()
    window.controls.angle_spin.setValue(35)
    gui.settle(window)
    assert not panel.apply_button.isEnabled()
    assert not window.plot.guide_item.boundary_traces
