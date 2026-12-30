"""Experimental plane advances and closure for one selected GB return."""

from pathlib import Path

import numpy as np

from ._qt import QtCore, QtGui, QtWidgets, pg
from .boundary import _note, _selector
from ..primary import primary, primary_csv


class ReturnPanel(QtWidgets.QWidget):
    """Keep a downstream analysis tied to the current physical return."""

    def __init__(self, owner, name, csv_writer):
        super().__init__()
        self.owner = owner
        self.periods = owner.controls.gb_periodicity
        self.result = None
        self.name = name
        self.csv_writer = csv_writer
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.reference = _note()
        layout.addWidget(self.reference)
        self.form = QtWidgets.QFormLayout()
        self.form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.anchor = QtWidgets.QComboBox()
        self.anchor.addItems(["G1", "G2"])
        self.anchor.currentIndexChanged.connect(self.sync)
        self.form.addRow("Anchor", self.anchor)
        layout.addLayout(self.form)
        actions = QtWidgets.QHBoxLayout()
        self.run = QtWidgets.QPushButton("Analyze")
        self.run.clicked.connect(self.analyze)
        self.export = QtWidgets.QPushButton(f"{name} CSV…")
        self.export.clicked.connect(self._choose_csv)
        actions.addWidget(self.run)
        actions.addWidget(self.export)
        layout.addLayout(actions)
        self.summary = _note()
        self.summary.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary)
        self.periods.reference_changed.connect(self.sync)

    def sync(self):
        reference = self.periods.selected_match()
        self.run.setEnabled(reference is not None)
        self.reference.setText(
            "Analyze GB periodicity and select a minimum first." if reference is None else
            f"GB repeat L = {reference['length']:.8g} a₀ · E = {reference['error']:.5g} a₀"
        )
        self.result = None
        self.export.setEnabled(False)
        self.summary.clear()
        self._show_result()

    def analyze(self):
        if self.owner.angle_preview_timer.isActive():
            self.owner._finish_angle_update()
        self.sync()
        reference = self.periods.selected_match()
        if reference is None:
            return
        state = self.owner.state
        try:
            self.result = self._calculate(state, reference)
        except ValueError as error:
            self.summary.setText(str(error))
            return
        self.summary.setText(self.result["summary"])
        self.export.setEnabled(True)
        self._show_result()

    def _choose_csv(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {self.name} analysis", f"gb_{self.name.lower()}.csv", "CSV file (*.csv)"
        )
        if filename:
            try:
                with Path(filename).open("w", newline="", encoding="utf-8") as stream:
                    stream.write(self.csv_writer(self.result))
            except OSError as error:
                QtWidgets.QMessageBox.warning(self, "Cannot export analysis", str(error))


class PrimaryPanel(ReturnPanel):
    def __init__(self, owner):
        super().__init__(owner, "Primary", primary_csv)
        self.family = QtWidgets.QLineEdit("111")
        self.family.setToolTip("Cubic plane family, e.g. 111 or 3 3 1")
        self.family.textChanged.connect(self.sync)
        self.family.returnPressed.connect(self.analyze)
        self.form.insertRow(0, "Plane family", self.family)
        self.layout().insertWidget(0, _note(
            "Count occupied plane intervals and compare closure in a common cubic frame. "
            "The circuit uses G2 − G1."
        ))
        self.overlays = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.overlays)
        form.setContentsMargins(0, 0, 0, 0)
        self.planes = _selector()
        self.planes.currentIndexChanged.connect(self.update_overlay)
        form.addRow("Plane set", self.planes)
        options = QtWidgets.QHBoxLayout()
        self.numbers = QtWidgets.QCheckBox("Show plane numbers")
        self.numbers.setChecked(True)
        self.numbers.toggled.connect(self.update_overlay)
        self.fit = QtWidgets.QPushButton("Fit band")
        self.fit.clicked.connect(self._fit)
        options.addWidget(self.numbers)
        options.addWidget(self.fit)
        form.addRow(options)
        self.hits = _note()
        form.addRow(self.hits)
        form.addRow(_note("G1 solid · G2 dashed · diamonds mark possible surplus crossings in (0, L]."))
        self.layout().addWidget(self.overlays)
        self.candidates = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.candidates)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(_note("Decomposition · perfect lattice vectors"))
        self.solutions = _selector()
        self.solutions.setAccessibleName("Candidate vector sums")
        self.solutions.currentIndexChanged.connect(self._select)
        layout.addWidget(self.solutions)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFixedHeight(120)
        layout.addWidget(self.details)
        self.layout().addWidget(self.candidates)
        self.sync()

    def _calculate(self, state, reference):
        return primary(state.crystal, state.angle_deg, state.deformations, state.selected_points,
                       reference, family=self.family.text(), anchor=self.anchor.currentIndex(),
                       translations=state.translations, grain_displacements=state.grain_displacements)

    def _show_result(self):
        planes = self.result["planes"] if self.result else []
        solutions = self.result["solutions"] if self.result else []
        self.overlays.setVisible(bool(planes))
        self.candidates.setVisible(bool(solutions))
        with QtCore.QSignalBlocker(self.planes), QtCore.QSignalBlocker(self.solutions):
            self.planes.clear()
            self.planes.addItem("Off", None)
            self.planes.addItem("All planes", "all")
            for index, plane in enumerate(planes):
                self.planes.addItem(plane["label"], index)
            if planes:
                self.planes.setCurrentIndex(2)
            self.solutions.clear()
            self.solutions.addItems([row["label"] for row in solutions])
        self._select()
        self.update_overlay()

    def _select(self):
        index = self.solutions.currentIndex()
        self.details.setPlainText(self.result["solutions"][index]["detail"] if index >= 0 else "")

    def update_overlay(self):
        key = self.planes.currentData()
        groups = self.result["planes"] if self.result and key is not None else []
        if groups and key != "all":
            groups = [groups[key]]
        text = []
        for group in groups:
            plane = " ".join(map(str, group["hkl"]))
            counts = " / ".join(str(v) if v is not None else "—" for v in group["intersections"])
            text.append(f"({plane}) · GB crossings G1 / G2 = {counts}")
        self.hits.setText("\n".join(text))
        self.owner.plot.primary_overlay.draw(groups, self.numbers.isChecked())

    def _fit(self):
        self.owner._flush_display_rotation()
        p, q = self.owner.state.selected_points
        t = (q - p) / np.linalg.norm(q - p)
        n = np.array([-t[1], t[0]])
        end = p + self.result["length"] * t
        corners = np.array([p+n, p-n, end+n, end-n])
        plot = self.owner.plot
        plot._fit_model_corners(corners)
        center, width, height = plot._view_geometry()
        clipped = np.any(np.abs(plot._to_view(corners) - center) > [.5 * width, .5 * height])
        self.summary.setText(self.result["summary"] + ("\nBand exceeds maximum field size." if clipped else ""))


class PrimaryOverlay(pg.GraphicsObject):
    """Finite plane segments with decluttered screen-space level numbers."""

    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setParentItem(plot.view_box)
        self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self._rect = QtCore.QRectF()
        self.segments = []
        self.hide()
        plot.view_box.sigRangeChanged.connect(self._refresh)
        plot.view_box.sigResized.connect(self._refresh)

    def draw(self, groups, numbers):
        self.segments = [line for group in groups for line in group["segments"]]
        self.numbers = numbers
        self.setVisible(bool(self.segments))
        self._refresh()

    def _refresh(self):
        if self.segments:
            self.prepareGeometryChange()
            self._rect = self.plot.view_box.rect()
            self.update()

    def boundingRect(self):  # noqa: N802 - Qt virtual
        return QtCore.QRectF(self._rect)

    def paint(self, painter, option, widget=None):
        if not self.segments:
            return
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setClipRect(self._rect, QtCore.Qt.ClipOperation.IntersectClip)
        font = QtGui.QFont()
        font.setPointSize(8)
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        pens = []
        for grain, color in enumerate(self.plot.owner.state.grain_colors):
            pen = pg.mkPen(color, width=1.6)
            pen.setCosmetic(False)
            if grain:
                pen.setDashPattern([3, 2])
            pens.append(pen)
        # Draw in ViewBox coordinates so label and diamond sizes do not
        # change when the map is enlarged or exported at a higher DPI.
        corners = np.array(self.plot.view_box.viewRange())
        scale = np.array([self._rect.width(), -self._rect.height()]) / np.ptp(corners, axis=1)
        offset = np.array([0., self._rect.height()]) - scale * corners[:, 0]
        ends = self.plot._to_view([line["ends"] for line in self.segments]) * scale + offset
        occupied = QtGui.QRegion()
        labels = []
        diamonds = []
        for line, points in zip(self.segments, ends):
            grain = line["grain"]
            painter.setPen(pens[grain])
            painter.drawLine(QtCore.QPointF(*points[0]), QtCore.QPointF(*points[1]))
            if line["extra"]:
                diamonds.append(self.plot._to_view(line["hit"]) * scale + offset)
            if self.numbers:
                text = str(line["index"])
                for x, y in (points if grain == 0 else points[::-1]):
                    width = metrics.horizontalAdvance(text) + 6
                    rect = QtCore.QRectF(x - width/2, y - 8, width, 16)
                    if self._rect.contains(rect) and not occupied.intersects(rect.toAlignedRect()):
                        occupied = occupied.united(rect.toAlignedRect())
                        labels.append((rect, grain, text))
                        break
        for rect, grain, text in labels:
            painter.fillRect(rect, QtGui.QColor(255, 255, 255, 235))
            painter.setPen(pens[grain].color())
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
        painter.setPen(pg.mkPen("#8d1c65", width=2))
        painter.setBrush(pg.mkBrush(255, 255, 255, 180))
        for x, y in diamonds:
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x + i, y + j)
                                               for i, j in ((0, -6), (6, 0), (0, 6), (-6, 0))]))
