"""Conditional projected phase drift from a selected lattice return."""

import numpy as np

from ._qt import QtCore, QtWidgets, pg
from .boundary import _note, _selector
from .primary import ReturnPanel
from .registry_plot import profile_graph
from ..secondary import secondary, secondary_csv


class SecondaryPanel(ReturnPanel):
    def __init__(self, owner):
        super().__init__(owner, "Secondary", secondary_csv)
        self.layout().insertWidget(0, _note(
            "Estimate a tangential beat using one grain as the reference. "
            "The initial phase at B1 is an assumption."
        ))
        self.mode = _selector()
        self.mode.addItem("Equal axial shifts", "relative")
        self.mode.addItem("Fixed layers", "strict")
        self.mode.setToolTip("Allow simultaneous shifts of equal axial height, or keep each layer fixed.")
        self.mode.currentIndexChanged.connect(self.sync)
        self.form.addRow("Axial mode", self.mode)
        self.phase0 = QtWidgets.QDoubleSpinBox()
        self.phase0.setDecimals(6)
        self.phase0.setRange(-10, 10)
        self.phase0.setSingleStep(.05)
        self.phase0.setSuffix(" cycles")
        self.phase0.valueChanged.connect(self.sync)
        self.form.addRow("Phase at B1", self.phase0)
        self.scale = _note()
        self.layout().addWidget(self.scale)
        self.mark = QtWidgets.QCheckBox("Mark λ and multiples of Λ on E(L)")
        self.mark.setChecked(True)
        self.mark.toggled.connect(self._mark)
        self.layout().addWidget(self.mark)
        self.chart = None
        self.sync()

    def _calculate(self, state, reference):
        return secondary(state.crystal, state.angle_deg, state.deformations, state.selected_points,
                         reference, anchor=self.anchor.currentIndex(), mode=self.mode.currentData(),
                         phase0=self.phase0.value(), max_length=self.periods.result["lengths"][-1],
                         grain_displacements=state.grain_displacements)

    def _show_result(self):
        if self.result is not None and self.chart is None:
            self.chart = PhaseChart()
            self.layout().addWidget(self.chart)
        if self.chart is not None:
            self.chart.set_profile(self.result)
        self.scale.clear()
        if self.result and self.result["spacing"] is not None:
            a0 = self.owner.state.parameters.lattice_constant
            spacing = self.result["spacing"] * a0 / 10
            self.scale.setText(f"Predicted Λ ≈ {spacing:.7g} nm at G1 a₀ = {a0:g} Å")
        self.mark.setVisible(bool(self.result and self.result["markers"]))
        self._mark()

    def _mark(self):
        if self.periods.curve is not None:
            markers = self.result["markers"] if self.result and self.mark.isChecked() else []
            self.periods.curve.set_markers(markers)


class PhaseChart(QtWidgets.QWidget):
    """Physical displacements and their phase in cycles at sampled GB positions."""

    def __init__(self):
        super().__init__()
        self.samples = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.graph = profile_graph("Drift / a₀")
        self.graph.setAccessibleName("Tangential phase drift and wrapped displacement")
        self.graph.scene().sigMouseClicked.connect(self._pick)
        layout.addWidget(self.graph)
        self.series, self.checks = {}, {}
        controls = QtWidgets.QHBoxLayout()
        for key, label, color in (("drift", "Drift", "#215dce"), ("wrapped", "Wrapped", "#b33d0c")):
            self.series[key] = self.graph.plot(pen=pg.mkPen(color, width=2), connect="finite")
            check = QtWidgets.QCheckBox(label)
            check.setStyleSheet(f"color: {color}; font-weight: bold")
            check.setChecked(True)
            check.toggled.connect(self._refresh)
            controls.addWidget(check)
            self.checks[key] = check
        self.reset = QtWidgets.QPushButton("Overview")
        self.reset.clicked.connect(self._overview)
        controls.addWidget(self.reset)
        layout.addLayout(controls)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#64748b", style=QtCore.Qt.PenStyle.DashLine))
        self.graph.addItem(self.cursor)
        self.selected = self.graph.plot(pen=None, symbol="o", symbolSize=10, symbolBrush=None,
                                        symbolPen=pg.mkPen("#17212b", width=1.7))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Inspect a phase sample")
        self.slider.valueChanged.connect(self._highlight)
        layout.addWidget(self.slider)
        self.readout = _note()
        self.readout.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.readout)
        layout.addWidget(_note("Wrapped drift lies in [−b/2, b/2). Click the curve or move the slider."))

    def set_profile(self, result):
        self.setVisible(result is not None)
        if result is None:
            self.samples = None
            self.readout.clear()
            for series in (*self.series.values(), self.selected):
                series.clear()
            return
        self.samples = {key: np.asarray([row[key] for row in result["phase"]])
                        for key in ("s", "cycles", "drift", "wrapped")}
        s = self.samples["s"]
        self.series["drift"].setData(s, self.samples["drift"])
        # Break at each half-integer phase crossing. Joining the two sides
        # draws spurious intermediate displacements at every branch change.
        folds = np.flatnonzero(np.diff(np.floor(self.samples["cycles"] + .5))) + 1
        self.series["wrapped"].setData(np.insert(s, folds, np.nan),
                                       np.insert(self.samples["wrapped"], folds, np.nan))
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setRange(0, len(s) - 1)
            self.slider.setValue(0)
        self._overview()
        self._refresh()

    def _overview(self):
        self.graph.setXRange(0, self.samples["s"][-1], padding=.04)

    def _refresh(self):
        if self.samples is None:
            return
        low, high = 0., 0.
        for key, series in self.series.items():
            shown = self.checks[key].isChecked()
            series.setVisible(shown)
            if shown:
                low = min(low, self.samples[key].min())
                high = max(high, self.samples[key].max())
        if low == high:
            low, high = -.05, .05
        self.graph.setYRange(low, high, padding=.09)
        self._highlight()

    def _highlight(self):
        i = self.slider.value()
        s = self.samples["s"][i]
        cycles = self.samples["cycles"][i]
        drift, wrapped = self.samples["drift"][i], self.samples["wrapped"][i]
        self.readout.setText(f"s = {s:.7g} a₀ · phase {cycles:+.7g} cycles\n"
                             f"Drift {drift:+.7g} a₀ · wrapped {wrapped:+.7g} a₀")
        self.cursor.setValue(s)
        values = [self.samples[key][i] for key, check in self.checks.items() if check.isChecked()]
        self.selected.setData([s] * len(values), values)
        low, high = self.graph.viewRange()[0]
        if not low <= s <= high:
            radius = (high - low) / 2
            self.graph.setXRange(s - radius, s + radius, padding=0)

    def _pick(self, event):
        if self.samples is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        box = self.graph.getViewBox()
        if box.sceneBoundingRect().contains(event.scenePos()):
            s = box.mapSceneToView(event.scenePos()).x()
            self.slider.setValue(int(np.argmin(abs(self.samples["s"] - s))))
