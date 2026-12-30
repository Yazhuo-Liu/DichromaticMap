"""Local registry overlays and discrete disregistry profiles."""

import numpy as np

from ._qt import QtCore, QtGui, QtWidgets, pg
from .boundary import _note


class RegistryOverlay:
    """Draw physical G2 → G1 vectors with no magnification."""

    def __init__(self, plot):
        self.plot = plot
        self._result = None
        self._angle = None
        self.band = QtWidgets.QGraphicsPolygonItem()
        self.band.setBrush(pg.mkBrush(8, 127, 115, 18))
        self.band.setPen(pg.mkPen("#087f73", width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.arrows = pg.PlotCurveItem(pen=pg.mkPen("#087f73", width=1.9), connect="pairs")
        self.coincident = pg.ScatterPlotItem(symbol="o", size=13, brush=None,
                                             pen=pg.mkPen("#087f73", width=1.9))
        self.unmatched = pg.ScatterPlotItem(symbol="x", size=9, pen=pg.mkPen("#6b4b85", width=1.4))
        self.selected = pg.ScatterPlotItem(symbol="o", size=18, brush=None,
                                           pen=pg.mkPen("#17212b", width=2.3))
        self.items = (self.band, self.arrows, self.coincident, self.unmatched, self.selected)
        for item, z in zip(self.items, (.4, 5, 5, 5, 6)):
            item.setZValue(z)
            item.hide()
            plot.plot_item.addItem(item, ignoreBounds=True)

    def draw(self, result, index):
        if result is None:
            self._result = None
            for item in self.items:
                self.plot.set_experimental_item_active(item, False)
            return
        angle = self.plot.owner.state.display_rotation_deg
        if result is not self._result or angle != self._angle:
            self._angle, self._result = angle, result
            corners = self.plot._to_view(result["band"])
            self.band.setPolygon(QtGui.QPolygonF([QtCore.QPointF(*p) for p in corners]))
            points = np.asarray([[row["p1"], row["p2"]] for row in result["pairs"]]).reshape(-1, 2, 2)
            tips, tails = points[:, 0], points[:, 1]
            d = tips - tails
            arms = np.column_stack((-d[:, 1], d[:, 0])) * .18
            bases = tips - d * .32
            links = np.stack((tails, tips, bases + arms, tips, bases - arms, tips), axis=1)
            links = self.plot._to_view(links.reshape(-1, 2))
            self.arrows.setData(*links.T, connect="pairs")
            self.plot._set_scatter(self.coincident, tips[np.linalg.norm(d, axis=1) < 1e-12])
            self.plot._set_scatter(self.unmatched, [u["point"] for u in result["unmatched"]])
            for item in (self.band, self.arrows, self.coincident, self.unmatched):
                self.plot.set_experimental_item_active(item, True)
        self.plot.set_experimental_item_active(self.selected, index >= 0)
        if index >= 0:
            row = result["pairs"][index]
            self.plot._set_scatter(self.selected, [row["p1"], row["p2"]])


def profile_graph(left_label):
    graph = pg.PlotWidget(background="w", enableMenu=False)
    graph.setFixedHeight(206)
    graph.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
    graph.hideButtons()
    graph.setMouseEnabled(x=True, y=False)
    graph.showGrid(x=True, y=True, alpha=.15)
    for axis, label in (("left", left_label), ("bottom", "s / a₀")):
        graph.setLabel(axis, label, color="#475569")
        graph.getAxis(axis).enableAutoSIPrefix(False)
    graph.addItem(pg.InfiniteLine(angle=0, pen=pg.mkPen("#94a3b8", width=1)))
    return graph


class RegistryChart(QtWidgets.QWidget):
    """One point per pair; neighboring s values can belong to unrelated rows."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.rows = []
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.graph = profile_graph("Disregistry / a₀")
        self.graph.setAccessibleName("Signed local disregistry along the GB")
        self.graph.scene().sigMouseClicked.connect(self._pick)
        layout.addWidget(self.graph)
        self.series = {}
        self.checks = {}
        legend = QtWidgets.QHBoxLayout()
        for key, label, symbol, size, color in (
            ("distance", "|d|", "o", 8, "#087f73"), ("dt", "dₜ", "s", 6, "#215dce"),
            ("dn", "dₙ", "t", 6, "#c44d1c"), ("dz", "dz", "+", 6, "#773daa"),
        ):
            check = QtWidgets.QCheckBox(label)
            check.setChecked(True)
            check.setStyleSheet(f"color: {color}; font-weight: bold")
            check.toggled.connect(self._refresh)
            self.checks[key] = check
            legend.addWidget(check)
            self.series[key] = self.graph.plot(pen=None, symbol=symbol, symbolSize=size,
                                               symbolBrush=color, symbolPen=None)
        self.selected = self.graph.plot(pen=None, symbol="o", symbolSize=13, symbolBrush=None,
                                        symbolPen=pg.mkPen("#17212b", width=1.7))
        layout.addLayout(legend)
        options = QtWidgets.QHBoxLayout()
        self.unwrapped = QtWidgets.QCheckBox("Unwrapped")
        self.unwrapped.setToolTip("Show uₜ and uₙ instead of dₜ and dₙ. |d| is the actual pair distance.")
        self.unwrapped.toggled.connect(self._refresh)
        options.addWidget(self.unwrapped)
        self.reset = QtWidgets.QPushButton("Overview")
        self.reset.clicked.connect(self._overview)
        options.addWidget(self.reset)
        layout.addLayout(options)
        layout.addWidget(_note("Click a point to inspect its pair. s is the midpoint along the GB."))

    def set_pairs(self, rows):
        self.rows = rows
        self.setVisible(bool(rows))
        self._refresh()
        self._overview()

    def _overview(self):
        start = self.panel.start.value()
        self.graph.setXRange(start, start + self.panel.length.value(), padding=.045)

    def _refresh(self):
        source = {key: key for key in self.series}
        if self.unwrapped.isChecked():
            source.update(dt="ut", dn="un")
        self.checks["dt"].setText(source["dt"][0] + "ₜ")
        self.checks["dn"].setText(source["dn"][0] + "ₙ")
        self.s = np.array([row["s"] for row in self.rows])
        self.values = []
        for key, series in self.series.items():
            if not self.checks[key].isChecked() or not self.rows:
                series.clear()
                continue
            values = np.array([row[source[key]] for row in self.rows])
            self.values.append(values)
            series.setData(self.s, values)
        if self.values:
            limit = max(.01, np.max(np.abs(self.values)))
            self.graph.setYRange(-limit, limit, padding=.08)
        self.highlight(self.panel.pairs.currentIndex())

    def highlight(self, index):
        if index < 0 or not self.values:
            self.selected.clear()
            return
        s = self.s[index]
        self.selected.setData([s] * len(self.values), [v[index] for v in self.values])
        low, high = self.graph.viewRange()[0]
        if not low <= s <= high:
            self._overview()

    def _pick(self, event):
        if not self.values or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        box = self.graph.getViewBox()
        if not box.sceneBoundingRect().contains(event.scenePos()):
            return
        point = box.mapSceneToView(event.scenePos())
        px, py = box.viewPixelSize()
        distance = np.hypot((self.s - point.x()) / px, (np.asarray(self.values) - point.y()) / py)
        self.panel.pairs.setCurrentIndex(int(np.argmin(distance) % len(self.s)))
