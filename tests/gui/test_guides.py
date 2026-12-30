"""Cubic trace overlays use material orientations but do not modify the pattern."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtCore, QtGui, QtWidgets

from dichromatic_map.crystal import rotation_matrix_2d

pytestmark = pytest.mark.gui


def show_guides(window):
    controls = window.controls
    controls.orientation_layers_tabs.setCurrentIndex(1)
    controls.guide_check.click()
    return controls, window.plot.guide_item


def assert_trace(ends, point, direction):
    for end in ends:
        offset = end - point
        assert abs(offset[0] * direction[1] - offset[1] * direction[0]) < 1e-10


def test_guides_tab_sizes_and_keyboard_navigation_in_narrow_dock(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    controls = window.controls
    dock = window.findChild(QtWidgets.QDockWidget)
    window.resizeDocks([dock], [300], QtCore.Qt.Horizontal)
    tabs = controls.orientation_layers_tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["ORIENTATION", "GUIDES", "LAYERS"]
    bar = tabs.tabBar()
    assert tabs.currentIndex() == 0
    bar.setFocus()
    gui.QtTest.keyClick(bar, QtCore.Qt.Key_Right)
    gui.settle(window)
    assert tabs.currentIndex() == 1 and tabs.tabToolTip(1) == "Crystal guides"
    assert bar.rect().contains(bar.tabRect(2))
    assert controls.guide_check.isVisible() and not controls.view_performance_section.isExpanded()
    for button in (controls.guide_pick_button, controls.guide_horizontal_button, controls.guide_vertical_button):
        assert tabs.currentWidget().rect().contains(button.geometry())
    guide_height = tabs.height()
    gui.QtTest.keyClick(bar, QtCore.Qt.Key_Right)
    gui.wait_for(window, lambda: tabs.height() < guide_height)
    assert tabs.currentIndex() == 2 and controls.no_layers_button.isVisible()
    gui.QtTest.keyClick(bar, QtCore.Qt.Key_Left)
    gui.wait_for(window, lambda: tabs.height() == guide_height)
    controls.guide_pick_button.click()
    gui.key(window, QtCore.Qt.Key_Escape)
    assert window.state.interaction_mode == "idle"
    gui.key(window, QtCore.Qt.Key_V)
    assert window.state.interaction_mode == "vector"
    gui.key(window, QtCore.Qt.Key_Escape)
    gui.key(window, QtCore.Qt.Key_R)
    assert controls.pick_gb_button.isChecked()
    assert tabs.currentIndex() == 1


def test_guides_show_zone_planes_then_direct_directions_and_follow_shear(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    state = window.state
    assert not window.plot.guide_item.isVisible()
    grains = list(state.grains)
    controls, item = show_guides(window)
    gui.settle(window)
    assert item.isVisible() and controls.guide_check.isVisible()
    assert len(item.traces) == 6
    for grain, plane, ends in item.traces:
        slope = {"(0 0 1)": 0., "(1 −1 1)": np.sqrt(2), "(1 −1 −1)": -np.sqrt(2)}[plane]
        direction = rotation_matrix_2d((1 - 2 * grain) * 11) @ [1, slope]
        assert_trace(ends, np.zeros(2), direction)
    controls.guide_checks[1]["111"].click()
    controls.guide_label_combo.setCurrentIndex(1)
    gui.settle(window)
    assert len(item.traces) == 4
    assert all(label.startswith("[") for _, label, _ in item.traces)
    assert all(old is actual for old, actual in zip(grains, state.grains))
    # Display rotation may require re-enumerating the viewport buffer.
    controls.rotation_spin.setValue(28)
    gui.settle(window)
    state.deformations = (np.array([[1., .3], [0., 1.]]), np.eye(2))
    window._start_parallel_regeneration(True)
    gui.settle(window)
    for grain, label, ends in item.traces:
        if grain == 0 and label == "[1 −1 −2]":
            direction = rotation_matrix_2d(28) @ state.deformations[0] @ rotation_matrix_2d(11) @ [1, np.sqrt(2)]
            assert_trace(ends, np.zeros(2), direction)
            break
    else:
        pytest.fail("Missing (1 −1 1) trace")


def test_guide_anchor_snap_free_position_and_session(gui, tmp_path):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    controls, item = show_guides(window)
    controls.rotation_spin.setValue(-37)
    gui.settle(window)
    controls.guide_pick_button.click()
    gui.click_plot(window, [1.01, 0.98])
    assert window.state.guides["anchor"] == [1., 1.]
    assert window.state.interaction_mode == "idle"
    controls.guide_pick_button.click()
    gui.click_plot(window, [0.5, -0.5])
    anchor = window.state.guides["anchor"]
    np.testing.assert_allclose(anchor, [0.5, -0.5], atol=0.02)
    controls.guide_label_combo.setCurrentIndex(1)
    controls.guide_pick_button.click()
    output = tmp_path / "guides.dmap"
    window.save_session(output)
    gui.key(window, QtCore.Qt.Key.Key_Escape)
    assert window.state.guides["anchor"] == anchor
    controls.guide_origin_button.click()
    assert window.state.guides["anchor"] == [0., 0.]
    controls.guide_check.click()
    assert not item.isVisible()

    window.load_session(output)
    gui.settle(window)
    assert window.state.interaction_mode == "idle"
    assert not controls.guide_pick_button.isChecked()
    assert window.state.guides["anchor"] == anchor
    assert controls.guide_check.isChecked() and item.isVisible()
    assert controls.guide_label_combo.currentData() == "direction"
    window.plot.view_box.translateBy(x=1, y=0.5)
    gui.settle(window)
    assert len(item.traces) == 4
    for _, _, ends in item.traces:
        assert_trace(ends, window.plot._to_view(anchor), ends[1] - ends[0])


def test_grain_specific_zone_availability_and_exports(gui, tmp_path):
    window = gui.window(lattice="FCC", axis="110", lattice2="BCC", axis2="111", angle_deg=0)
    controls, item = show_guides(window)
    gui.settle(window)
    assert controls.guide_checks[0]["111"].isEnabled()
    assert not controls.guide_checks[1]["111"].isEnabled()
    assert all(grain == 0 for grain, _, _ in item.traces)
    controls.guide_checks[1]["110"].click()
    assert sum(grain == 1 for grain, _, _ in item.traces) == 3
    for enabled in (True, False):
        controls.guide_check.setChecked(enabled)
        gui.settle(window)
        for clean in (True, False):
            window.save(tmp_path / f"{enabled}-{clean}.png", clean=clean)
    for clean in (True, False):
        on, off = [QtGui.QImage(str(tmp_path / f"{enabled}-{clean}.png")) for enabled in (True, False)]
        assert not on.isNull() and not off.isNull()
        assert (on == off) == clean


def test_trace_alignment_keeps_center_and_indices_at_full_precision(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=22)
    controls, item = show_guides(window)
    controls.guide_pick_button.click()
    gui.click_plot(window, [1., .25])
    anchor = list(window.state.guides["anchor"])
    combo = controls.guide_align_combo
    name = next(combo.itemText(i) for i in range(combo.count())
                if combo.itemText(i).startswith("G1  (1 −1 1)"))
    combo.setCurrentText(name)
    controls.guide_checks[0]["100"].click()
    controls.guide_label_combo.setCurrentIndex(1)
    assert combo.currentText() == name
    window.plot.view_box.translateBy(x=.375, y=-.25)
    gui.settle(window)
    before = window.plot._from_view(window.plot._view_geometry()[0])
    # A pending display rotation should be committed before selecting the
    # nearest of the two equivalent horizontal orientations.
    controls.rotation_spin.setValue(122)
    controls.guide_horizontal_button.click()
    gui.settle(window)
    expected = 180 - (11 + np.degrees(np.arctan(np.sqrt(2))))
    assert abs(window.state.display_rotation_deg - expected) < 1e-11
    for button, index, rotation in (
        (controls.guide_horizontal_button, 1, expected),
        (controls.guide_vertical_button, 0, expected - 90),
    ):
        button.click()
        gui.settle(window)
        assert abs(window.state.display_rotation_deg - rotation) < 1e-11
        ends = next(ends for g, label, ends in item.traces if g == 0 and label == "[1 −1 −2]")
        assert abs(ends[1][index] - ends[0][index]) < 1e-11
        assert window.state.guides["anchor"] == anchor
        assert window.state.angle_deg == 22
        np.testing.assert_array_equal(window.state.deformations, [np.eye(2)] * 2)
        np.testing.assert_allclose(window.plot._from_view(window.plot._view_geometry()[0]), before, atol=1e-11)


def test_gb_alignment_without_guides_and_missing_zone_hint(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    controls = window.controls
    assert not controls.guide_horizontal_button.isEnabled()
    controls.pick_gb_button.click()
    gui.click_plot(window, [0., 0.])
    gui.click_plot(window, [2., 1.])
    points = np.array(window.state.selected_points)
    assert controls.guide_align_combo.currentText() == "GB"
    controls.rotation_spin.setValue(-170)
    controls.guide_horizontal_button.click()
    gui.settle(window)
    expected = 180 - np.degrees(np.arctan(.5))
    assert abs(window.state.display_rotation_deg - expected) < 1e-11
    np.testing.assert_array_equal(window.state.selected_points, points)
    np.testing.assert_allclose(window.plot.boundary_item.getData()[1], 0., atol=1e-11)
    assert not window.state.guides["enabled"]
    controls.axis_combo.setCurrentIndex(controls.axis_combo.findData("111"))
    gui.settle(window)
    show_guides(window)
    assert not controls.guide_vertical_button.isEnabled()
    assert "Select a family" in controls.guide_anchor_label.text()
    controls.guide_checks[0]["110"].click()
    assert controls.guide_vertical_button.isEnabled()
    assert "Select a family" not in controls.guide_anchor_label.text()


def test_guides_reclip_after_panning_past_origin_and_back(gui):
    window = gui.window(lattice="FCC", axis="110", angle_deg=0)
    _, item = show_guides(window)
    box = window.plot.view_box
    assert len(item.traces) == 6
    # Move past the original buffer. Only the horizontal (001) traces cross
    # this new view. Their endpoints must now be on its left and right edges.
    box.translateBy(x=24, y=0)
    gui.settle(window)
    assert len(item.traces) == 2
    for _, plane, ends in item.traces:
        assert plane == "(0 0 1)"
        np.testing.assert_allclose(np.array(ends)[:, 0], box.viewRange()[0], atol=1e-11)
    box.translateBy(x=0, y=12)
    gui.settle(window)
    assert not item.traces and not item.isVisible()
    box.translateBy(x=-24, y=-12)
    gui.settle(window)
    assert len(item.traces) == 6 and item.isVisible()
