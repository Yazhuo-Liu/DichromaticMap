"""Opt-in TEM snapshots remain independent of the interactive pattern."""

from copy import deepcopy
from io import BytesIO
import json
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
from PySide6 import QtCore, QtGui

from dichromatic_map.ui import tem

pytestmark = pytest.mark.gui


def fake_result():
    """Asymmetric pixels make GUI orientation and export assertions meaningful."""
    pixels = np.array([[0, 70, 255], [220, 130, 20]], dtype=np.uint8)
    image = QtGui.QImage(pixels.data, 3, 2, 3, QtGui.QImage.Format.Format_Grayscale8)
    encoded = QtCore.QByteArray()
    stream = QtCore.QBuffer(encoded)
    stream.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(stream, "PNG")
    png = bytes(encoded)
    stream.close()
    metadata = {"warnings": ["Test sampling warning"], "backend": "test-scheduler-only"}
    intensity = np.array([[0.5, 0.8, 1.5], [1.4, 1.1, 0.6]], dtype=np.float32)
    output = BytesIO()
    np.savez_compressed(output, intensity=intensity, metadata=np.array(json.dumps(metadata)))
    return SimpleNamespace(intensity=intensity, metadata=metadata,
                           to_png_bytes=lambda: png, to_npz_bytes=lambda: output.getvalue())


def open_dialog(window):
    window.controls.tem_preview_button.click()
    return window._tem_dialog


def finish(gui, window, dialog):
    gui.wait_for(window, lambda: dialog._future is None,
                 diagnostics=lambda: dialog.result_label.text())


def test_tem_is_opt_in_and_snapshot_copies_current_physical_view(gui, monkeypatch):
    window = gui.window(lattice="FCC", axis="110", lattice2="BCC", axis2="111", lattice_ratio=.8)

    def unexpected(*_args):
        pytest.fail("Opening a preview must not compute automatically")

    monkeypatch.setattr(tem, "_simulate_preview", unexpected)
    dialog = open_dialog(window)
    assert not dialog.isModal()
    assert dialog.result is None and dialog._future is None
    assert not dialog.png_button.isEnabled()
    assert dialog.source_combo.currentData() == "grain1"
    assert dialog.defocus_spin.value() == -100
    assert dialog.cs_spin.value() == 0
    assert open_dialog(window) is dialog
    window.controls.rotation_spin.setValue(31)
    gui.settle(window)
    window.state.deformations = (np.array([[1.01, .02], [0, 1]]), np.eye(2))
    window.state.translations = np.array([[.2, .3], [0, 0]])
    window.state.grain_displacements = [[{"delta": [.5, 0], "bounds": None}], []]
    window.state.selected_points = [np.array([-1., 0]), np.array([1., 0])]
    snapshot = tem.structure_snapshot(window)
    assert snapshot["lattice"] == ["FCC", "BCC"]
    assert snapshot["axis"] == ["110", "111"]
    assert snapshot["scale"] == .8
    assert snapshot["lattice_constant"] == 3.52
    assert snapshot["display_rotation_deg"] == 31
    x0, x1, y0, y1 = window.plot._view_range()
    np.testing.assert_allclose(snapshot["center"], [(x0+x1)/2, (y0+y1)/2])
    assert snapshot["width"] == pytest.approx(x1-x0)
    assert snapshot["height"] == pytest.approx(y1-y0)
    before = deepcopy(snapshot)
    window.state.translations[0, 0] = 7
    window.state.deformations[0][0, 0] = 9
    window.state.grain_displacements[0][0]["delta"][0] = 8
    window.state.selected_points[0][0] = -9
    assert snapshot == before
    assert "visible_layers" not in snapshot


def test_tem_worker_keeps_main_plot_interactive_and_exports_captured_result(gui, monkeypatch, tmp_path):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    result = fake_result()
    started, release = Event(), Event()
    calls = []
    main_thread = get_ident()

    def calculate(structure, parameters):
        calls.append((get_ident(), deepcopy(structure), deepcopy(parameters)))
        started.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(tem, "_simulate_preview", calculate)
    dialog = open_dialog(window)
    executor = None
    try:
        dialog.simulate_button.click()
        executor = dialog._executor
        gui.wait_for(window, started.is_set)
        assert calls[0][0] != main_thread
        assert dialog._executor is not window.compute.local_thread_executor
        assert not dialog.simulate_button.isEnabled()
        dialog.start()
        assert len(calls) == 1, "a second request cannot queue behind a running calculation"
        window.controls.angle_spin.setValue(10)
        dialog.defocus_spin.setValue(400)
        gui.settle(window)
        assert window.state.angle_deg == 10
        assert calls[0][1]["angle_deg"] == 0
        assert calls[0][2]["defocus_angstrom"] == -100
        release.set()
        finish(gui, window, dialog)
        assert dialog.result is result
        assert "defocus -100 Å" in dialog.result_label.text()
        assert "angle 0°" in dialog.result_label.text()
        assert "snapshot" in dialog.result_label.text()
        assert "Test sampling warning" in dialog.result_label.text()
        assert dialog.png_button.isEnabled() and dialog.npz_button.isEnabled()
        png = tmp_path / "tem.png"
        npz = tmp_path / "tem.npz"
        dialog.save_png(png)
        dialog.save_npz(npz)
        assert png.read_bytes() == result.to_png_bytes()
        image = QtGui.QImage(str(png))
        assert (image.width(), image.height()) == (3, 2)
        assert image.pixelColor(0, 0).red() == 0
        assert image.pixelColor(2, 0).red() == 255
        assert image.pixelColor(0, 1).red() == 220
        with np.load(npz, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["intensity"], result.intensity)
            assert json.loads(str(archive["metadata"])) == result.metadata
        assert window.state.angle_deg == 10
    finally:
        release.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def test_tem_snapshot_commits_pending_angle_and_display_rotation(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    window.controls.rotation_spin.setValue(29)
    window.controls.angle_spin.setValue(13)
    # Do not settle: a click immediately after typing must use the new inputs,
    # even though the ordinary plot may still be preparing its render buffers.
    snapshot = tem.structure_snapshot(window)
    assert snapshot["angle_deg"] == 13
    assert snapshot["display_rotation_deg"] == 29
    gui.settle(window)


def test_cancel_discards_running_result_before_allowing_retry(gui, monkeypatch):
    window = gui.window()
    started, release = Event(), Event()
    result = fake_result()
    calls = []

    def calculate(*_args):
        calls.append(1)
        started.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(tem, "_simulate_preview", calculate)
    dialog = open_dialog(window)
    executor = None
    try:
        dialog.start()
        executor = dialog._executor
        gui.wait_for(window, started.is_set)
        dialog.cancel_button.click()
        assert "finishes in the background" in dialog.result_label.text()
        assert not dialog.simulate_button.isEnabled()
        dialog.start()
        assert len(calls) == 1
        release.set()
        finish(gui, window, dialog)
        assert dialog.result is None
        assert not dialog.png_button.isEnabled()
        assert dialog.simulate_button.isEnabled()
        dialog.start()
        finish(gui, window, dialog)
        assert len(calls) == 2 and dialog.result is result
    finally:
        release.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def test_tem_failure_removes_prior_export_and_next_run_recovers(gui, monkeypatch):
    window = gui.window()
    result = fake_result()
    calls = []

    def calculate(*_args):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("Choose an actual element symbol")
        return result

    monkeypatch.setattr(tem, "_simulate_preview", calculate)
    dialog = open_dialog(window)
    for attempt in range(3):
        dialog.start()
        finish(gui, window, dialog)
        if attempt == 1:
            assert dialog.result is None
            assert "Choose an actual element symbol" in dialog.result_label.text()
            assert not dialog.png_button.isEnabled()
            with pytest.raises(ValueError, match="before exporting"):
                dialog.save_png("unused.png")
        else:
            assert dialog.result is result and dialog.png_button.isEnabled()


def test_closing_tem_discards_pending_result_and_reopens_cleanly(gui, monkeypatch):
    window = gui.window()
    result = fake_result()
    started, release = Event(), Event()

    def calculate(*_args):
        started.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(tem, "_simulate_preview", calculate)
    dialog = open_dialog(window)
    executor = None
    try:
        dialog.start()
        executor = dialog._executor
        gui.wait_for(window, started.is_set)
        dialog.close()
        assert dialog._closed
        assert window._tem_dialog is None
        replacement = open_dialog(window)
        assert replacement is not dialog
        replacement.start()
        assert replacement._future is None
        assert not replacement.simulate_button.isEnabled()
        assert "No additional calculation was queued" in replacement.result_label.text()
        release.set()
        executor.shutdown(wait=True, cancel_futures=True)
        gui.wait_for(window, lambda: replacement.simulate_button.isEnabled())
        assert replacement.result is None and replacement._future is None
        window.close()
        assert replacement._closed
    finally:
        release.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def test_tem_calculates_real_image_and_raw_data_without_changing_main_state(gui, tmp_path):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    before = [grain.positions.copy() for grain in window.state.grains]
    dialog = open_dialog(window)
    dialog.pixels_combo.setCurrentIndex(0)
    dialog.start()
    finish(gui, window, dialog)
    assert dialog.result is not None, dialog.result_label.text()
    assert dialog.result.intensity.dtype == np.float32
    assert max(dialog.result.intensity.shape) == 128
    assert np.ptp(dialog.result.intensity) > 1e-5
    for expected, grain in zip(before, window.state.grains):
        np.testing.assert_array_equal(expected, grain.positions)
    output = tmp_path / "actual-tem.npz"
    dialog.save_npz(output)
    with np.load(output, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["intensity"], dialog.result.intensity)
        metadata = json.loads(str(archive["metadata"]))
        assert metadata == dialog.result.metadata
    intensity = dialog.result.intensity.copy()
    window.controls.no_layers_button.click()
    gui.settle(window)
    dialog.start()
    finish(gui, window, dialog)
    np.testing.assert_array_equal(dialog.result.intensity, intensity)


def test_tem_boundary_requires_explicit_line_and_can_retry_after_selection(gui):
    window = gui.window(lattice="SC", axis="100", angle_deg=0)
    dialog = open_dialog(window)
    dialog.pixels_combo.setCurrentIndex(0)
    dialog.source_combo.setCurrentIndex(2)
    assert dialog.arrangement_combo.isEnabled()
    dialog.start()
    finish(gui, window, dialog)
    assert dialog.result is None
    assert "TEM preview failed" in dialog.result_label.text()
    assert "boundary" in dialog.result_label.text().lower()
    assert not dialog.png_button.isEnabled()
    window.state.selected_points = [np.array([0., -1.]), np.array([0., 1.])]
    dialog.start()
    finish(gui, window, dialog)
    assert dialog.result is not None, dialog.result_label.text()
    assert dialog.result.metadata["parameters"]["source"] == "boundary"
    assert dialog.result.metadata["structure"]["boundary"] == [[0, -1], [0, 1]]
