"""GB plane indexing, explicit rigid alignment and fixed-angle construction."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtWidgets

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


def test_align_specific_pair_retains_b1_and_signed_members_after_reranking(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=85)
    c, state = window.controls, window.state
    dock = window.findChild(QtWidgets.QDockWidget)
    window.resizeDocks([dock], [300], gui.QtCore.Qt.Horizontal)
    c.pick_gb_button.click()
    gui.settle(window)
    sites = state.grains[0].positions[state.visible_atom_masks[0]]
    gui.click_plot(window, sites[np.argmin(np.linalg.norm(sites - [1., 0.], axis=1))])
    origin = state.selected_points[0].copy()
    assert np.linalg.norm(origin) > .5
    c.rotation_spin.setValue(-31)
    gui.settle(window)
    panel = set_mode(window, "families")
    assert not panel.align_button.isEnabled()
    panel.preview_button.click()
    panel.solutions.setCurrentIndex(1)
    assert not panel.align_button.isEnabled()
    assert "0–90°" in panel.alignment_note.text()
    assert panel.apply_button.isEnabled()
    panel.solutions.setCurrentIndex(2)
    panel.follows.setCurrentIndex(1)
    panel.apply_button.click()
    c.gb_periodicity.run.click()
    assert c.gb_periodicity.result and state.angle_deg == 85
    option = panel.options[2]
    assert option["gap"] < 0
    assert option["planes"] == ["(1 −1 1)", "(3 −3 1)"]
    assert panel.alignment_note.text() == "Target θ = 22.00171367°"
    gui.settle(window)
    assert panel.align_button.isVisible() and panel.align_button.isEnabled()
    assert panel.align_button.width() >= panel.align_button.minimumSizeHint().width()
    panel.align_button.click()
    gui.settle(window)
    expected = np.degrees(np.arctan(2 * np.sqrt(2) / 7))
    assert state.angle_deg == pytest.approx(expected, abs=1e-12)
    assert state.angle_deg == state.pending_angle == option["alignment"]["angle"]
    assert panel.solutions.currentIndex() == 0
    assert panel.options[0]["planes"] == option["planes"]
    assert state.display_rotation_deg == -31
    assert c.gb_periodicity.result is None
    np.testing.assert_array_equal(state.selected_points[0], origin)
    np.testing.assert_allclose(state.selected_points[1] - origin, option["alignment"]["vector"])
    np.testing.assert_array_equal(state.deformations, [np.eye(2)] * 2)
    for grain, plane in zip(panel.result["grains"], option["planes"]):
        nearest = grain["candidates"][0]
        assert nearest["plane"] == plane and abs(nearest["deviation"]) < 1e-10
    # Reapplying an already aligned pair does not require a new orientation.
    window._replace_displacements([[], [dict(bounds=None, delta=[.02, 0.])]], "Shift G2")
    gui.settle(window)
    assert panel.align_button.isEnabled()
    panel.align_button.click()
    assert state.grain_displacements[1] and state.angle_deg == option["alignment"]["angle"]
    np.testing.assert_array_equal(state.selected_points[0], origin)


def test_computed_alignment_bypasses_nearby_preset_but_manual_angle_still_snaps(gui, tmp_path):
    window = gui.window(lattice="FCC", axis="110", angle_deg=20)
    c = window.controls
    panel = set_mode(window, "families")
    panel.hmax.setValue(17)
    panel.family1.setText("9 9 17")
    panel.family2.setText("13 13 12")
    panel.preview_button.click()
    target = panel.options[0]["alignment"]["angle"]
    assert target == pytest.approx(20.04470934769067, abs=1e-12)
    panel.align_button.click()
    gui.settle(window)
    assert window.state.angle_deg == window.state.pending_angle == target
    np.testing.assert_array_equal(window.state.selected_points[0], np.zeros(2))
    assert all(abs(g["candidates"][0]["deviation"]) < 1e-10 for g in panel.result["grains"])
    assert c.preset_combo.currentIndex() == 0 and window.common_cell is None
    assert c.angle_exact_label.text() == "Exact θ = 20.04470935°"
    title = window.plot.plot_item.titleLabel.item.toPlainText()
    assert "20.04470935°" in title and "Σ" not in title
    session = tmp_path / "aligned.dmap"
    window.save_session(session)
    c.angle_spin.setValue(20.05)
    gui.settle(window)
    assert window.state.angle_deg == pytest.approx(20.049975724151484, abs=1e-12)
    assert c.preset_combo.currentIndex() > 0 and "quaternion" in c.angle_exact_label.text()
    window.load_session(session)
    gui.settle(window)
    assert window.state.angle_deg == target and c.preset_combo.currentIndex() == 0
    assert panel.result and not panel.align_button.isEnabled()


def test_pair_alignment_protects_moves_and_applied_manual_strain(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    state, c = window.state, window.controls
    panel = set_mode(window, "families")
    panel.family1.setText("331")
    panel.family2.setText("111")
    panel.preview_button.click()
    assert panel.align_button.isEnabled()
    window._replace_displacements([[], [dict(bounds=None, delta=[.02, 0.])]], "Shift G2")
    gui.settle(window)
    assert not panel.align_button.isEnabled() and "Reset translations" in panel.alignment_note.text()
    panel.align_button.click()
    assert state.grain_displacements[1] and state.angle_deg == 22
    c.translation_reset_button.click()
    gui.settle(window)
    assert panel.align_button.isEnabled()
    panel.apply_button.click()
    c.gb_periodicity.run.click()
    c.gb_periodicity.symmetry.use.click()
    gui.settle(window)
    c.near_button.click()
    gui.settle(window)
    c.manual_strain_button.click()
    gui.settle(window)
    fit = state.manual_strain_fit
    assert fit is not None
    panel.preview_button.click()
    assert not panel.align_button.isEnabled() and "unstrained" in panel.alignment_note.text()
    assert panel.apply_button.isEnabled()
    panel.align_button.click()
    assert state.manual_strain_fit is fit and state.angle_deg == 22
