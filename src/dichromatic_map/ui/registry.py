"""Transient registry measurements on a fixed strip of the dichromatic map."""

from pathlib import Path

import numpy as np

from ._qt import QtCore, QtWidgets
from .boundary import _note, _selector
from .registry_plot import RegistryChart
from ..crystal import layer_name
from ..registry import registry, registry_csv


def _distance(low, high, value, step=1.):
    spin = QtWidgets.QDoubleSpinBox()
    spin.setDecimals(6)
    spin.setRange(low, high)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setSuffix(" a₀")
    return spin


class RegistryPanel(QtWidgets.QWidget):
    """Measure the infinite lattices independently of the current viewport."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.result = self.chart = self._key = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_note(
            "Compare sites at the same axial height in a strip along B1 → B2. "
            "Uses both full lattices, independent of display filters."
        ))
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.start = _distance(-10000., 10000., 0.)
        self.length = _distance(.01, 1000., 30.)
        self.half_width = _distance(.001, 20., 1., .1)
        self.cutoff = _distance(.001, 5., .5, .05)
        self.start.setToolTip("Signed offset along the GB from B1")
        self.half_width.setToolTip("Distance on each side of the GB")
        for text, spin in (("Start", self.start), ("Length", self.length),
                           ("Half-width", self.half_width), ("Max distance", self.cutoff)):
            form.addRow(text, spin)
            spin.valueChanged.connect(self.sync)
        self.layer = _selector()
        self.layer.currentIndexChanged.connect(self.sync)
        form.addRow("Axial layer", self.layer)
        self.mode = _selector()
        for label, mode in (("Mutual nearest", "mutual"), ("Directed G1 → G2", "directed"),
                            ("Ordered", "ordered")):
            self.mode.addItem(label, mode)
        self.mode.currentIndexChanged.connect(self.sync)
        self.mode.setToolTip(
            "Mutual nearest retains reciprocal neighbors. Directed finds G2 neighbors of each G1 site. "
            "Ordered aligns rows and sites without crossing within a row."
        )
        form.addRow("Method", self.mode)
        layout.addLayout(form)
        self.reference = QtWidgets.QCheckBox("Use selected GB repeat")
        self.reference.setToolTip("Use the selected translation directions to define rows in both grains.")
        self.reference.toggled.connect(self.sync)
        layout.addWidget(self.reference)
        self.reference_hint = _note()
        layout.addWidget(self.reference_hint)
        actions = QtWidgets.QHBoxLayout()
        self.run = QtWidgets.QPushButton("Analyze")
        self.run.clicked.connect(self.analyze)
        self.export = QtWidgets.QPushButton("Pairs CSV…")
        self.export.clicked.connect(self._choose_csv)
        actions.addWidget(self.run)
        actions.addWidget(self.export)
        layout.addLayout(actions)
        self.status = _note()
        self.status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.show_overlay = QtWidgets.QCheckBox("Show overlay")
        self.show_overlay.setChecked(True)
        self.show_overlay.toggled.connect(self.update_overlay)
        self.fit = QtWidgets.QPushButton("Fit band")
        self.fit.clicked.connect(self._fit)
        navigation = QtWidgets.QHBoxLayout()
        navigation.addWidget(self.show_overlay)
        navigation.addWidget(self.fit)
        layout.addLayout(navigation)
        self.key = _note("Arrows G2 → G1 · circles for coincident sites · × unmatched")
        layout.addWidget(self.key)
        self.pairs = _selector()
        self.pairs.setAccessibleName("Registry pairs in the GB strip")
        self.pairs.currentIndexChanged.connect(self._select)
        layout.addWidget(self.pairs)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Selected registry pair")
        self.details.setFixedHeight(170)
        layout.addWidget(self.details)
        owner.controls.gb_periodicity.reference_changed.connect(self.sync)
        self.sync()

    def _options(self):
        selected = self.owner.controls.gb_periodicity.selected_match()
        return dict(start=self.start.value(), length=self.length.value(),
                    width=self.half_width.value(), cutoff=self.cutoff.value(),
                    layer=self.layer.currentData(), mode=self.mode.currentData(),
                    reference=selected if self.reference.isChecked() else None)

    def sync(self):
        state = self.owner.state
        layers = state.crystal.layer_counts[0]
        if self.layer.count() != layers + 1:
            with QtCore.QSignalBlocker(self.layer):
                self.layer.clear()
                self.layer.addItem("All shared heights", None)
                for index in range(layers):
                    self.layer.addItem(f"G1 · {layer_name(index)}", index)
        selected = self.owner.controls.gb_periodicity.selected_match()
        self.reference.setEnabled(selected is not None)
        if selected is None:
            with QtCore.QSignalBlocker(self.reference):
                self.reference.setChecked(False)
            hint = "Select a minimum in GB periodicity to use it as a reference."
        else:
            hint = f"GB repeat L = {selected['length']:.8g} a₀ · E = {selected['error']:.5g} a₀"
        self.reference_hint.setText(hint)
        key = (id(state), self.owner._geometry_signature(), tuple(np.ravel(state.selected_points)),
               self._options())
        if key == self._key:
            return
        self._key = key
        self.run.setEnabled(len(state.selected_points) == 2)
        self.status.setText("" if self.run.isEnabled() else "Pick or define a GB first.")
        self._show_result(None)

    def analyze(self):
        if self.owner.angle_preview_timer.isActive():
            self.owner._finish_angle_update()
        state = self.owner.state
        self.sync()
        if not self.run.isEnabled():
            return
        try:
            result = registry(state.crystal, state.angle_deg, state.deformations, state.selected_points,
                              translations=state.translations, grain_displacements=state.grain_displacements,
                              **self._options())
        except ValueError as error:
            self.status.setText(str(error))
            self._show_result(None)
            return
        self.status.setText(result["summary"])
        self._show_result(result)

    def _show_result(self, result):
        self.result = result
        rows = result["pairs"] if result is not None else []
        self.export.setEnabled(result is not None)
        for widget in (self.key, self.show_overlay, self.fit):
            widget.setVisible(result is not None)
        for widget in (self.pairs, self.details):
            widget.setVisible(bool(rows))
        with QtCore.QSignalBlocker(self.pairs):
            self.pairs.clear()
            self.pairs.addItems([row["label"] for row in rows])
        if rows and self.chart is None:
            self.chart = RegistryChart(self)
            self.layout().insertWidget(self.layout().indexOf(self.pairs), self.chart)
        if self.chart is not None:
            self.chart.set_pairs(rows)
        self._select()

    def _select(self):
        index = self.pairs.currentIndex()
        if index < 0:
            self.details.clear()
        else:
            m = self.result["pairs"][index]
            self.chart.highlight(index)
            lines = [
                f"{index + 1} / {self.pairs.count()}    s = {m['s']:.8g}    |d| = {m['distance']:.7g}",
                f"G1 − G2    dₜ = {m['dt']:+.7g}    dₙ = {m['dn']:+.7g}",
                f"dz = {m['dz']:+.7g}    G2 branch {m['branch']}",
                f"uₜ = {m['ut']:+.7g}    uₙ = {m['un']:+.7g}",
            ]
            for g, layer in ((1, m['layer']), (2, m['layer2'])):
                x, y = m[f"p{g}"]
                lines.append(f"{m[f'id{g}']} · {layer_name(layer)} · row {m[f'row{g}']}")
                lines.append(f"(x, y) = ({x:.7g}, {y:.7g})")
            if m["branch_tie"]:
                lines.append("Two equally close unwrapping branches")
            if m["tie"]:
                lines.append("Equal-distance alternative")
            if m["competing"]:
                lines.append("Other candidates: " + ", ".join(map(str, m["competing"])))
            self.details.setPlainText("\n".join(lines))
        self.update_overlay()

    def update_overlay(self):
        shown = self.result if self.show_overlay.isChecked() else None
        self.owner.plot.registry_overlay.draw(shown, self.pairs.currentIndex())

    def _fit(self):
        self.owner._flush_display_rotation()
        self.show_overlay.setChecked(True)
        plot = self.owner.plot
        corners = np.asarray(self.result["band"])
        plot._fit_model_corners(corners)
        center, width, height = plot._view_geometry()
        warning = np.any(np.abs(plot._to_view(corners) - center) > [.5 * width, .5 * height])
        self.status.setText(self.result["summary"] + ("\nBand exceeds maximum field size." if warning else ""))

    def _choose_csv(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export local registry", "gb_registry.csv", "CSV file (*.csv)"
        )
        if filename:
            try:
                with Path(filename).open("w", newline="", encoding="utf-8") as stream:
                    stream.write(registry_csv(self.result))
            except OSError as error:
                QtWidgets.QMessageBox.warning(self, "Cannot export local registry", str(error))
