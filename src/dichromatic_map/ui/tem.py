"""An opt-in TEM preview of a frozen structure and microscope setup.

The preview owns its worker and image. It never replaces the interactive
pattern, mutates its physical state, or reads Qt widgets from a worker thread.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from ._qt import QtCore, QtGui, QtWidgets
from ..compute import run_numerical_task


def structure_snapshot(owner):
    """Copy physical inputs and the displayed rectangle without render caches."""
    owner._flush_display_rotation()
    if (owner.state.angle_update_active or owner.angle_preview_timer.isActive()
            or abs(owner.state.pending_angle - owner.state.angle_deg) > 1e-12):
        owner._finish_angle_update()
    state = owner.state
    x0, x1, y0, y1 = owner.plot._view_range()
    return {
        "lattice": list(state.crystal.lattices),
        "axis": list(state.crystal.axes),
        "scale": float(state.crystal.scale),
        "lattice_constant": float(state.parameters.lattice_constant),
        "angle_deg": float(state.angle_deg),
        "width": x1 - x0, "height": y1 - y0,
        "center": [(x0 + x1) / 2, (y0 + y1) / 2],
        "display_rotation_deg": float(state.display_rotation_deg),
        "deformations": np.asarray(state.deformations).tolist(),
        "translations": np.asarray(state.translations).tolist(),
        "grain_displacements": deepcopy(state.grain_displacements),
        "boundary": [np.asarray(point).tolist() for point in state.selected_points],
    }


def _simulate_preview(structure, parameters):
    # Import on demand: launching the ordinary viewer does not load the TEM
    # implementation or allocate its FFT grids.
    from ..tem import simulate_tem_preview

    return simulate_tem_preview(structure, parameters)


class TEMPreviewDialog(QtWidgets.QDialog):
    """Modeless microscope controls with one bounded calculation at a time."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Simulated TEM · fast preview")
        self.resize(960, 700)
        self.setMinimumSize(760, 540)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._executor = None
        self._future = None
        self._cancelled = False
        self._waiting_for_retired = False
        self._closed = False
        self.result = None
        self.result_inputs = None
        self._pending_inputs = None
        self._pixmap = None
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(25)
        self._timer.timeout.connect(self._poll)
        self._create_controls()

    def _create_controls(self):
        layout = QtWidgets.QVBoxLayout(self)
        explanation = QtWidgets.QLabel(
            "Fast phase-object preview, not a multislice or quantitative TEM simulation. "
            "Each run captures the current view and physical structure. All axial layers "
            "contribute; atom colors, symbols and layer visibility do not change the specimen."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        body = QtWidgets.QHBoxLayout()
        settings = QtWidgets.QWidget()
        settings.setMaximumWidth(330)
        form = QtWidgets.QFormLayout(settings)
        form.setContentsMargins(0, 0, 12, 0)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.source_combo = QtWidgets.QComboBox()
        for label, source in (("Grain 1", "grain1"), ("Grain 2", "grain2"),
                              ("Grain boundary · two sides", "boundary")):
            self.source_combo.addItem(label, source)
        form.addRow("Specimen", self.source_combo)
        self.arrangement_combo = QtWidgets.QComboBox()
        self.arrangement_combo.addItem("G1 left / G2 right", 1)
        self.arrangement_combo.addItem("G1 right / G2 left", 2)
        self.arrangement_combo.setEnabled(False)
        form.addRow("GB arrangement", self.arrangement_combo)
        self.source_combo.currentIndexChanged.connect(
            lambda: self.arrangement_combo.setEnabled(self.source_combo.currentData() == "boundary")
        )
        self.element_inputs = [QtWidgets.QLineEdit("Ni"), QtWidgets.QLineEdit("Ni")]
        for grain, element in enumerate(self.element_inputs, 1):
            element.setMaxLength(3)
            element.setToolTip("Chemical element symbol; choose the actual element in this grain.")
            form.addRow(f"G{grain} element", element)

        def number(label, minimum, maximum, value, step=1, decimals=2):
            control = QtWidgets.QDoubleSpinBox()
            control.setRange(minimum, maximum)
            control.setDecimals(decimals)
            control.setSingleStep(step)
            control.setValue(value)
            form.addRow(label, control)
            return control

        self.energy_spin = number("Voltage / keV", 20, 1000, 200)
        self.thickness_spin = number("Thickness / Å", 0.1, 1000, 50, 5)
        self.defocus_spin = number("Defocus / Å", -20000, 20000, -100, 10)
        self.defocus_spin.setToolTip("Negative defocus means underfocus in this preview model.")
        self.cs_spin = number("Cs / mm", -10, 10, 0, 0.1, 3)
        self.aperture_spin = number("Aperture / mrad", 0.1, 100, 20)
        self.pixels_combo = QtWidgets.QComboBox()
        for pixels in (128, 256, 512):
            self.pixels_combo.addItem(f"{pixels} pixels (long edge)", pixels)
        self.pixels_combo.setCurrentIndex(1)
        form.addRow("Resolution", self.pixels_combo)
        help_text = QtWidgets.QLabel(
            "For a boundary specimen, pick B1 and B2 in the main plot first. "
            "The arrangement above defines the specimen; display-side filters are ignored. "
            "Choose the actual elements and thickness before comparing contrast."
        )
        help_text.setWordWrap(True)
        form.addRow(help_text)
        body.addWidget(settings)
        self.image_label = QtWidgets.QLabel("Click Simulate to generate a preview.")
        self.image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(330, 300)
        self.image_label.setStyleSheet("background: #ffffff; border: 1px solid #cbd5e1;")
        self.image_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                       QtWidgets.QSizePolicy.Policy.Expanding)
        body.addWidget(self.image_label, 1)
        layout.addLayout(body, 1)
        self.result_label = QtWidgets.QLabel("No preview calculated. The main pattern stays interactive.")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result_label)
        row = QtWidgets.QHBoxLayout()
        self.simulate_button = QtWidgets.QPushButton("Simulate current view")
        self.cancel_button = QtWidgets.QPushButton("Cancel result")
        self.png_button = QtWidgets.QPushButton("Save TEM PNG…")
        self.npz_button = QtWidgets.QPushButton("Save intensity + metadata…")
        self.cancel_button.setEnabled(False)
        self.png_button.setEnabled(False)
        self.npz_button.setEnabled(False)
        for button in (self.simulate_button, self.cancel_button, self.png_button, self.npz_button):
            row.addWidget(button)
        layout.addLayout(row)
        self.simulate_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        self.png_button.clicked.connect(lambda: self._choose_export("png"))
        self.npz_button.clicked.connect(lambda: self._choose_export("npz"))

    def parameters(self):
        return {
            "source": self.source_combo.currentData(),
            "arrangement": self.arrangement_combo.currentData(),
            "elements": [element.text().strip() for element in self.element_inputs],
            "energy_kev": self.energy_spin.value(),
            "thickness_angstrom": self.thickness_spin.value(),
            "defocus_angstrom": self.defocus_spin.value(),
            "cs_mm": self.cs_spin.value(),
            "aperture_mrad": self.aperture_spin.value(),
            "pixels": self.pixels_combo.currentData(),
        }

    def _clear_result(self):
        self.result = None
        self.result_inputs = None
        self._pixmap = None
        self.image_label.clear()
        self.png_button.setEnabled(False)
        self.npz_button.setEnabled(False)

    def start(self):
        if self._closed or self._future is not None:
            return
        retired = self.owner._tem_background_future
        if retired is not None and not retired.done():
            self._waiting_for_retired = True
            self.simulate_button.setEnabled(False)
            self.result_label.setText("The previous preview is finishing in the background. No additional calculation was queued.")
            self._timer.start()
            return
        self.owner._tem_background_future = None
        self._waiting_for_retired = False
        self._clear_result()
        try:
            structure = structure_snapshot(self.owner)
            parameters = self.parameters()
            # JSON also verifies that no mutable model objects or Qt widgets
            # accidentally enter the worker request.
            self._pending_inputs = json.loads(json.dumps([structure, parameters], allow_nan=False))
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tem-preview")
            self._future = self._executor.submit(
                run_numerical_task, _simulate_preview, *self._pending_inputs
            )
            self.owner._tem_background_future = self._future
        except Exception as error:
            self.result_label.setText(f"TEM preview failed: {error}")
            self.image_label.setText("No preview available.")
            self._pending_inputs = None
            return
        self._cancelled = False
        self.simulate_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.result_label.setText("Calculating the captured structure and parameters. The main plot remains interactive.")
        self.image_label.setText("Calculating TEM preview…")
        self._timer.start()

    def cancel(self):
        if self._future is None:
            return
        self._cancelled = True
        self._future.cancel()
        self.cancel_button.setEnabled(False)
        self.image_label.setText("Preview cancelled.")
        self.result_label.setText(
            "Result discarded. If calculation has started, it finishes in the background "
            "before another run can begin."
        )
        self._poll()

    def _poll(self):
        if self._closed:
            return
        if self._waiting_for_retired:
            retired = self.owner._tem_background_future
            if retired is not None and not retired.done():
                return
            self.owner._tem_background_future = None
            self._waiting_for_retired = False
            self._timer.stop()
            self.simulate_button.setEnabled(True)
            self.result_label.setText("The earlier calculation has finished. Ready to simulate the current view.")
            return
        if self._future is None or not self._future.done():
            return
        future, self._future = self._future, None
        if self.owner._tem_background_future is future:
            self.owner._tem_background_future = None
        inputs, self._pending_inputs = self._pending_inputs, None
        self._timer.stop()
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self._cancelled:
            self.result_label.setText("Preview cancelled. Ready to capture a new structure and parameters.")
            return
        try:
            result = future.result()
            image = QtGui.QImage.fromData(result.to_png_bytes(), "PNG")
            if image.isNull():
                raise ValueError("The preview produced an unreadable image")
            self.result = result
            self.result_inputs = inputs
            self._pixmap = QtGui.QPixmap.fromImage(image)
            self._show_image()
            structure, parameters = inputs
            ny, nx = result.intensity.shape
            dx = structure["width"] * structure["lattice_constant"] / nx
            dy = structure["height"] * structure["lattice_constant"] / ny
            note = (
                f"Captured view · {parameters['source']} · {nx} × {ny} pixels · "
                f"sampling {dx:.4g} × {dy:.4g} Å/pixel\n"
                f"Elements {' / '.join(parameters['elements'])} · angle {structure['angle_deg']:.6g}° · "
                f"a₀ {structure['lattice_constant']:g} Å\n"
                f"{parameters['energy_kev']:g} keV · thickness {parameters['thickness_angstrom']:g} Å · "
                f"defocus {parameters['defocus_angstrom']:g} Å · Cs {parameters['cs_mm']:g} mm · "
                f"aperture {parameters['aperture_mrad']:g} mrad\n"
                "Preview and exports retain this snapshot; changes to the main plot or controls require a new run. "
                "PNG shows contrast-scaled intensity; NPZ retains the raw intensity and metadata."
            )
            warnings = result.metadata.get("warnings", [])
            if warnings:
                note += "\n" + "\n".join(str(warning) for warning in warnings)
            self.result_label.setText(note)
            self.png_button.setEnabled(True)
            self.npz_button.setEnabled(True)
        except Exception as error:
            self._clear_result()
            self.image_label.setText("No preview available.")
            self.result_label.setText(f"TEM preview failed: {error}")

    def _show_image(self):
        if self._pixmap is not None:
            self.image_label.setPixmap(self._pixmap.scaled(
                self.image_label.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):  # noqa: N802 - Qt event API
        super().resizeEvent(event)
        if hasattr(self, "image_label"):
            self._show_image()

    def save_png(self, path):
        if self.result is None:
            raise ValueError("Calculate a TEM preview before exporting")
        Path(path).write_bytes(self.result.to_png_bytes())

    def save_npz(self, path):
        if self.result is None:
            raise ValueError("Calculate a TEM preview before exporting")
        Path(path).write_bytes(self.result.to_npz_bytes())

    def _choose_export(self, kind):
        if self.result is None:
            return
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save TEM preview" if kind == "png" else "Save raw TEM intensity and metadata",
            f"dichromatic-tem.{kind}",
            "PNG image (*.png)" if kind == "png" else "NumPy archive (*.npz)",
        )
        if filename:
            try:
                (self.save_png if kind == "png" else self.save_npz)(filename)
            except Exception as error:
                self.result_label.setText(f"TEM export failed: {error}")

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        if self._future is not None:
            self._future.cancel()
            if self._future.done() and self.owner._tem_background_future is self._future:
                self.owner._tem_background_future = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._future = None
        self._pending_inputs = None

    def closeEvent(self, event):  # noqa: N802 - Qt event API
        self.shutdown()
        super().closeEvent(event)

    def reject(self):
        self.shutdown()
        super().reject()
