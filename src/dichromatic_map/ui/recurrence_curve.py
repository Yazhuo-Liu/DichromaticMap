"""Explore the sampled recurrence functions and select computed local minima."""

import numpy as np

from ._qt import QtCore, QtWidgets, pg
from .boundary import _note


class RecurrenceCurve(QtWidgets.QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.markers = []
        self.lengths = np.empty(0)
        self.errors = np.empty(0)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.graph = pg.PlotWidget(background="w", enableMenu=False)
        self.graph.setAccessibleName("GB return error versus translation length")
        self.graph.setFixedHeight(210)
        self.graph.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.graph.hideButtons()
        self.graph.setMouseEnabled(x=True, y=False)
        self.graph.showGrid(x=True, y=True, alpha=.15)
        self.graph.setLabel("left", "Distance / a₀", color="#475569")
        self.graph.setLabel("bottom", "L / a₀", color="#475569")
        for axis in ("left", "bottom"):
            self.graph.getAxis(axis).enableAutoSIPrefix(False)
        self.graph.scene().sigMouseClicked.connect(self._pick)
        layout.addWidget(self.graph)
        self.series = {}
        self.checks = {}
        legend = QtWidgets.QHBoxLayout()
        # Draw the two grain distances above the thicker envelope, with
        # complementary dashes so equal distances remain recognizable.
        for key, label in (("error", "E"), ("d1", "d₁"), ("d2", "d₂")):
            curve = self.graph.plot()
            check = QtWidgets.QCheckBox(label)
            check.setChecked(True)
            check.toggled.connect(curve.setVisible)
            self.series[key] = curve
            self.checks[key] = check
            legend.addWidget(check)
        self.set_colors()
        self.graph.getViewBox().sigXRangeChanged.connect(self._update_opacity)
        self.graph.getViewBox().sigXRangeChanged.connect(self._layout_markers)
        self.checks["error"].toggled.connect(self._update_opacity)
        self.threshold = pg.InfiniteLine(angle=0, pen=pg.mkPen(
            "#64748b", width=1.3, style=QtCore.Qt.PenStyle.DashLine
        ))
        self.graph.addItem(self.threshold)
        self.minima = self.graph.plot(pen=None, symbol="o", symbolSize=7,
                                      symbolBrush="#087f73", symbolPen="w")
        self.selected = self.graph.plot(pen=None, symbol="o", symbolSize=13,
                                        symbolBrush=None, symbolPen=pg.mkPen("#17212b", width=2))
        layout.addLayout(legend)
        layout.addWidget(_note("Dashed line = tolerance. Click near a minimum to select it. Scroll to zoom."))
        controls = QtWidgets.QHBoxLayout()
        self.focus = QtWidgets.QPushButton("Focus")
        self.focus.setToolTip("Zoom in on the selected minimum")
        self.focus.clicked.connect(self._focus)
        self.reset = QtWidgets.QPushButton("Overview")
        self.reset.clicked.connect(self._overview)
        self.export = QtWidgets.QPushButton("Curve CSV…")
        self.export.setToolTip("Export all curve samples")
        self.export.clicked.connect(lambda: panel._choose_csv(curve=True))
        for button in (self.focus, self.reset, self.export):
            button.setStyleSheet("padding: 2px 3px; font-size: 9pt")
            controls.addWidget(button)
        layout.addLayout(controls)

    def set_markers(self, markers):
        """C2 reference lengths are annotations, independent of the E minima."""
        plot = self.panel.owner.plot
        for marker in self.markers:
            plot.set_experimental_item_active(marker, False)
            self.graph.removeItem(marker)
        self.markers.clear()
        for i, item in enumerate(markers):
            color = "#6d28d9" if item["label"] == "λ" else "#b33d0c"
            marker = pg.InfiniteLine(
                pos=item["length"], angle=90,
                pen=pg.mkPen(color, width=1.7, style=QtCore.Qt.PenStyle.DashLine),
                label=item["label"],
                labelOpts=dict(position=.9 if not i % 2 else .72, color=color, fill=(255, 255, 255, 230)),
            )
            marker.setToolTip(f"{item['label']} = {item['length']:.8g} a₀")
            self.graph.addItem(marker, ignoreBounds=True)
            plot.set_experimental_item_active(marker, True)
            self.markers.append(marker)
        self._layout_markers()

    def _layout_markers(self):
        # Retain each line, but suppress overlapping labels at coarse zoom.
        low, high = self.graph.viewRange()[0]
        gap = 34 * (high - low) / max(1, self.graph.getViewBox().width())
        previous = [None, None]
        for i, marker in enumerate(self.markers):
            x = marker.value()
            last = previous[i % 2]
            shown = low <= x <= high and (last is None or abs(x - last) > gap)
            marker.label.setVisible(shown)
            if shown:
                previous[i % 2] = x

    def set_colors(self):
        for i, (key, color) in enumerate(zip(self.series, ("#087f73", *self.panel.owner.state.grain_colors))):
            pen = pg.mkPen(color, width=1.5 if i else 2.8)
            if i:
                pen.setDashPattern([4, 5])
                pen.setDashOffset((i - 1) * 4.5)
            self.series[key].setPen(pen)
            self.checks[key].setStyleSheet(f"color: {color}; font-weight: bold")

    def _update_opacity(self):
        # On a dense overview a full-strength pair of dashed curves can
        # obscure E completely. Restore them on zoom or when E is hidden.
        low, high = self.graph.viewRange()[0]
        opacity = 1.
        if self.checks["error"].isChecked() and high > low:
            opacity = max(.35, min(1., self.graph.width() / (8 * (high - low))))
        for key in ("d1", "d2"):
            self.series[key].setOpacity(opacity)

    def show_result(self, result):
        if result is None:
            self.hide()
            self.lengths = self.errors = np.empty(0)
            for curve in (*self.series.values(), self.minima, self.selected):
                curve.clear()
            return
        self.show()
        self.set_colors()
        self.threshold.setValue(self.panel.owner.state.gb_tolerance)
        for key, curve in self.series.items():
            curve.setData(result["lengths"], result[key])
        # Minima come from the exact envelope pieces, never from the plotted polyline.
        self.lengths = np.array([m["length"] for m in result["matches"]])
        self.errors = np.array([m["error"] for m in result["matches"]])
        self.minima.setData(self.lengths, self.errors)
        self.focus.setEnabled(bool(len(self.lengths)))
        self._overview()

    def _overview(self):
        result = self.panel.result
        if result is None:
            return
        self.graph.setXRange(0, result["lengths"][-1], padding=.04)
        self.graph.setYRange(0, max(max(result["error"]), self.threshold.value()), padding=.09)

    def _focus(self):
        index = self.panel.matches.currentIndex()
        if index < 0:
            return
        # Resolve close neighbors without altering any analysis bounds.
        adjacent = self.lengths[max(0, index - 1):index + 2]
        radius = min(2., 1.4 * np.diff(adjacent).min(initial=np.inf))
        length = self.lengths[index]
        self.graph.setXRange(length - radius, length + radius, padding=0)

    def highlight(self, index):
        if index < 0:
            self.selected.clear()
            return
        length = self.lengths[index]
        self.selected.setData([length], [self.errors[index]])
        low, high = self.graph.viewRange()[0]
        if not low <= length <= high:
            radius = (high - low) / 2
            self.graph.setXRange(length - radius, length + radius, padding=0)

    def _pick(self, event):
        if not len(self.lengths) or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        box = self.graph.getViewBox()
        if not box.sceneBoundingRect().contains(event.scenePos()):
            return
        # Use both coordinates in pixels so vertically separated returns
        # with near-identical lengths can be distinguished in the overview.
        point = box.mapSceneToView(event.scenePos())
        px, py = box.viewPixelSize()
        distance = np.hypot((self.lengths - point.x()) / px, (self.errors - point.y()) / py)
        self.panel.matches.setCurrentIndex(int(np.argmin(distance)))
