"""Transient second-edge choices for the selected layer-preserving GB return."""

import numpy as np

from ._qt import QtCore, QtWidgets
from .boundary import _note, _selector
from ..state import CellVertex
from ..symmetry_cells import symmetry_cells


class SymmetryCellPanel(QtWidgets.QWidget):
    def __init__(self, periods):
        super().__init__()
        self.periods = periods
        self.owner = periods.owner
        self.result = None
        self._transferred = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        self.message = _note()
        layout.addWidget(self.message)
        self.show_cell = QtWidgets.QCheckBox("Show symmetry cell")
        self.show_cell.setChecked(True)
        self.show_cell.setToolTip("G1 solid, G2 dashed. Each outline uses its own lattice vertices.")
        self.show_cell.toggled.connect(self.update_overlay)
        layout.addWidget(self.show_cell)
        self.edge_label = _note("Second edge · G1 solid / G2 dashed")
        layout.addWidget(self.edge_label)
        self.candidates = _selector()
        self.candidates.setStyleSheet("QComboBox { font-size: 8pt; padding: 1px 4px; }")
        self.candidates.setAccessibleName("Symmetry-related second edge")
        self.edge_label.setBuddy(self.candidates)
        self.candidates.currentIndexChanged.connect(self._select)
        layout.addWidget(self.candidates)
        self.summary = _note()
        self.summary.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        actions = QtWidgets.QHBoxLayout()
        self.fit = QtWidgets.QPushButton("Fit cell")
        self.fit.clicked.connect(self._fit)
        self.use = QtWidgets.QPushButton("Use cell")
        self.use.setToolTip("Copy both sets of four vertices to Manual common cell without applying strain.")
        self.use.clicked.connect(self._use)
        actions.addWidget(self.fit)
        actions.addWidget(self.use)
        layout.addLayout(actions)
        self.hint = _note()
        layout.addWidget(self.hint)
        periods.reference_changed.connect(self._refresh)
        self.hide()

    def selected(self):
        index = self.candidates.currentIndex()
        return self.result["candidates"][index] if index >= 0 else None

    def refresh_cutoff(self):
        # A stricter distance cutoff can change eligibility or ranking but
        # should not replace an edge that the user explicitly chose.
        if self.periods.selected_match() is not None:
            self._refresh(keep=self.selected())

    def _refresh(self, *, keep=None):
        reference = self.periods.selected_match()
        self.result = None
        if reference is not None:
            state = self.owner.state
            try:
                self.result = symmetry_cells(
                    state.crystal, state.angle_deg, state.deformations, state.selected_points,
                    reference, translations=state.translations,
                    grain_displacements=state.grain_displacements,
                    cutoff=self.owner.controls.local_distance_spin.value(),
                )
            except ValueError as error:
                self.result = {"message": str(error), "candidates": []}
        options = self.result["candidates"] if self.result else []
        self.setVisible(reference is not None)
        for widget in (self.show_cell, self.edge_label, self.candidates, self.summary, self.fit, self.use):
            widget.setVisible(bool(options))
        with QtCore.QSignalBlocker(self.candidates):
            self.candidates.clear()
            self.candidates.addItems([choice["label"] for choice in options])
            if keep is not None:
                for index, choice in enumerate(options):
                    if np.array_equal(choice["vertices"], keep["vertices"]):
                        self.candidates.setCurrentIndex(index)
                        break
            elif self._transferred:
                self._transferred = False
                with QtCore.QSignalBlocker(self.show_cell):
                    self.show_cell.setChecked(True)
        self._select()

    def _select(self):
        choice = self.selected()
        self.message.setText(self.result["message"] if self.result else "")
        self.candidates.setToolTip(self.candidates.currentText())
        self.summary.setText(choice["summary"] if choice else "")
        self.update_transfer()
        self.update_overlay()

    def update_overlay(self):
        choice = self.selected() if self.show_cell.isChecked() else None
        self.owner.plot._draw_symmetry_cell(choice["vertices"] if choice else None)

    def update_transfer(self):
        choice = self.selected()
        state = self.owner.state
        if choice is None:
            reason = ""
        elif (state.near_cell is not None or state.manual_strain_fit is not None
              or self.owner._has_displacements() or self.owner._custom_position_base()):
            reason = "Restore the original unstrained lattices and reset moves before using this cell."
        elif state.manual_vertices:
            reason = "Clear the current vertices in Manual common cell before using another cell."
        elif not choice["eligible"]:
            reason = "Check the local pair distance in Near-CSL."
        else:
            reason = ""
        self.hint.setText(reason)
        self.hint.setVisible(bool(reason))
        self.use.setEnabled(choice is not None and not reason)

    def _fit(self):
        self.owner._flush_display_rotation()
        self.show_cell.setChecked(True)
        plot = self.owner.plot
        corners = np.asarray(self.selected()["vertices"]).reshape(-1, 2)
        plot._fit_model_corners(corners)
        center, width, height = plot._view_geometry()
        clipped = np.any(np.abs(plot._to_view(corners) - center) > [.5 * width, .5 * height])
        self.message.setText(self.result["message"] + ("\nCell exceeds maximum field size." if clipped else ""))

    def _use(self):
        owner = self.owner
        if owner.angle_preview_timer.isActive():
            owner._finish_angle_update()
        self.periods.sync()
        self.update_transfer()
        if not self.use.isEnabled():
            return
        choice = self.selected()
        # Both grain vertices, not their common plotting midpoint, are needed
        # for layer counts and for any later explicit strain calculation.
        pairs = np.asarray(choice["vertices"], dtype=float).transpose(1, 0, 2)
        owner.state.manual_vertices = [
            CellVertex(pair.mean(axis=0), 0, source, pair.copy(), owner._second_layer(0))
            for pair, source in zip(pairs, choice["sources"])
        ]
        owner.state.manual_local_cutoff = None
        self._transferred = True
        self.show_cell.setChecked(False)
        owner._set_mode("idle")
        owner._queue_manual_count()
        if all(source == "CSL" for source in choice["sources"]):
            hint = "All four vertex pairs coincide. No strain is needed."
        else:
            hint = "Original positions retained. Optional selected-cell strain fitting requires Near-CSL."
        controls = owner.controls
        controls.manual_strain_note.setText(hint)
        controls.manual_section.toggle.setChecked(True)
        QtCore.QTimer.singleShot(0, controls.scroll, lambda: controls.scroll.ensureWidgetVisible(controls.manual_info))
