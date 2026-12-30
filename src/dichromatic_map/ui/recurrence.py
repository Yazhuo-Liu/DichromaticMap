"""One-dimensional, layer-preserving recurrence along a fixed tilt GB."""

from pathlib import Path

import numpy as np

from ._qt import QtCore, QtWidgets
from .boundary import _note, _selector
from .recurrence_curve import RecurrenceCurve
from .symmetry_cells import SymmetryCellPanel
from ..recurrence import recurrence, recurrence_csv, recurrence_curve_csv


class RecurrencePanel(QtWidgets.QWidget):
    reference_changed = QtCore.Signal()

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.result = None
        self._key = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_note(
            "Same axial layer · B1 → B2. E(L) = max(d₁, d₂). "
            "A small return error alone does not establish a CSL."
        ))
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.max_length = QtWidgets.QDoubleSpinBox()
        self.max_length.setRange(1., 1000.)
        self.max_length.setDecimals(5)
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(0., .5)
        self.tolerance.setDecimals(8)
        self.tolerance.setSingleStep(.01)
        for spin in (self.max_length, self.tolerance):
            spin.setSuffix(" a₀")
            spin.valueChanged.connect(self._limits_changed)
        form.addRow("Max length", self.max_length)
        form.addRow("Tolerance", self.tolerance)
        layout.addLayout(form)
        actions = QtWidgets.QHBoxLayout()
        self.run = QtWidgets.QPushButton("Analyze")
        self.run.clicked.connect(self.analyze)
        self.export = QtWidgets.QPushButton("Matches CSV…")
        self.export.clicked.connect(self._choose_csv)
        actions.addWidget(self.run)
        actions.addWidget(self.export)
        layout.addLayout(actions)
        self.status = _note()
        layout.addWidget(self.status)
        self.curve = None
        self.match_label = _note("G1 ∶ G2 step counts · L and E in G1 a₀")
        layout.addWidget(self.match_label)
        self.matches = _selector()
        self.matches.setStyleSheet("QComboBox { font-size: 9pt; padding: 1px 12px 1px 4px; }")
        self.match_label.setBuddy(self.matches)
        self.matches.setAccessibleName("G1 ∶ G2 step counts for layer-preserving GB returns")
        self.matches.currentIndexChanged.connect(self._select)
        layout.addWidget(self.matches)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setStyleSheet("font-size: 9pt")
        self.details.setMinimumHeight(19 * self.details.fontMetrics().lineSpacing() + 12)
        self.details.setAccessibleName("Selected GB return")
        self.details.setToolTip(
            "p₁ and p₂ are same-layer row steps projected along the GB. "
            "s follows B1 → B2, q follows the left normal. "
            "k uses the layer basis, v uses the analysis frame."
        )
        layout.addWidget(self.details)
        navigation = QtWidgets.QHBoxLayout()
        self.show_vectors = QtWidgets.QCheckBox("Show vectors")
        self.show_vectors.setChecked(True)
        self.show_vectors.setToolTip("From B1: ideal L·t (diamond), G1 (square), G2 (circle).")
        self.show_vectors.toggled.connect(self._update_vectors)
        self.fit = QtWidgets.QPushButton("Fit view")
        self.fit.clicked.connect(self._fit)
        navigation.addWidget(self.show_vectors)
        navigation.addWidget(self.fit)
        layout.addLayout(navigation)
        self.symmetry = SymmetryCellPanel(self)
        layout.addWidget(self.symmetry)

    def _limits_changed(self):
        state = self.owner.state
        if self.sender() is self.max_length:
            state.gb_max_length = self.max_length.value()
        else:
            state.gb_tolerance = self.tolerance.value()
        self.sync()

    def sync(self):
        state = self.owner.state
        key = (id(state), self.owner._geometry_signature(), tuple(np.ravel(state.selected_points)),
               state.gb_max_length, state.gb_tolerance)
        if key == self._key:
            return
        self._key = key
        with QtCore.QSignalBlocker(self.max_length), QtCore.QSignalBlocker(self.tolerance):
            self.max_length.setValue(state.gb_max_length)
            self.tolerance.setValue(state.gb_tolerance)
        self.result = None
        self._show_matches()
        regional = any(op["bounds"] is not None for group in state.grain_displacements for op in group)
        self.run.setEnabled(len(state.selected_points) == 2 and not regional)
        if regional:
            self.status.setText("Reset rectangular shifts first. They break uniform lattice translations.")
        elif len(state.selected_points) != 2:
            self.status.setText("Pick or define a GB first.")
        else:
            self.status.setText("Analyze local minima within the chosen tolerance.")

    def analyze(self):
        if self.owner.angle_preview_timer.isActive():
            self.owner._finish_angle_update()
        state = self.owner.state
        self.sync()
        if not self.run.isEnabled():
            return
        try:
            self.result = recurrence(
                state.crystal, state.angle_deg, state.deformations, state.selected_points,
                state.gb_max_length, state.gb_tolerance,
            )
        except ValueError as error:
            self.result = None
            self.status.setText(str(error))
        else:
            if not self.result["matches"]:
                self.status.setText("No qualifying minima within these limits.")
        self._show_matches()

    def _show_matches(self):
        if self.result is not None and self.curve is None:
            self.curve = RecurrenceCurve(self)
            self.layout().insertWidget(self.layout().indexOf(self.match_label), self.curve)
        if self.curve is not None:
            self.curve.show_result(self.result)
        rows = self.result["matches"] if self.result else []
        self.export.setEnabled(bool(rows))
        for widget in (self.match_label, self.matches, self.details, self.show_vectors, self.fit):
            widget.setVisible(bool(rows))
        with QtCore.QSignalBlocker(self.matches):
            self.matches.clear()
            self.matches.addItems([row["label"] for row in rows])
        self._select()

    def _select(self):
        index = self.matches.currentIndex()
        self.matches.setToolTip(self.matches.currentText())
        if self.curve is not None:
            self.curve.highlight(index)
        if index < 0:
            self.details.clear()
        else:
            count = len(self.result["matches"])
            self.status.setText(f"{index + 1} / {count} by increasing length.")
            self.details.setPlainText(self.selected_match()["summary"])
        self._update_vectors()
        self.reference_changed.emit()

    def selected_match(self):
        index = self.matches.currentIndex()
        return self.result["matches"][index] if index >= 0 else None

    def reference_label(self):
        return f"GB repeat · G1 ∶ G2 step counts\n{self.matches.currentText()}"

    def _points(self):
        start = self.owner.state.selected_points[0]
        row = self.result["matches"][self.matches.currentIndex()]
        ideal = row["length"] * np.asarray(self.result["tangent"])
        return start + np.array([[0., 0.], ideal, row["v1"], row["v2"]])

    def _update_vectors(self):
        show = self.show_vectors.isChecked() and self.matches.currentIndex() >= 0
        self.owner.plot._draw_recurrence(self._points() if show else None)

    def _fit(self):
        self.owner._flush_display_rotation()
        self.show_vectors.setChecked(True)
        points = self._points()
        plot = self.owner.plot
        plot._fit_model_corners(points)
        center, width, height = plot._view_geometry()
        if np.any(np.abs(plot._to_view(points) - center) > [.5 * width, .5 * height]):
            self.status.setText("Return exceeds maximum field size. Showing the center of the vectors.")

    def _choose_csv(self, *, curve=False):
        title = "Export GB recurrence curve" if curve else "Export GB recurrence"
        suggested = "gb_recurrence_curve.csv" if curve else "gb_recurrence.csv"
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, title, suggested, "CSV file (*.csv)"
        )
        if filename:
            try:
                with Path(filename).open("w", newline="", encoding="utf-8") as stream:
                    export = recurrence_curve_csv if curve else recurrence_csv
                    stream.write(export(self.result))
            except OSError as error:
                QtWidgets.QMessageBox.warning(self, "Cannot export GB recurrence", str(error))
