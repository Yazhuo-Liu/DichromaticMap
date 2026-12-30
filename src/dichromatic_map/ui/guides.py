"""Clipped crystal traces and screen-sized labels on the pattern."""

import numpy as np

from ._qt import QtCore, QtGui, pg
from ..guides import crystal_guides


class CrystalGuides(pg.GraphicsObject):
    """Draw through one fixed analysis point, independent of atom visibility."""

    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setParentItem(plot.view_box)
        self.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self._rect = QtCore.QRectF()
        self._key = None
        self.traces = []
        self.boundary_traces = []
        self.hide()

    def catalog(self):
        state = self.plot.owner.state
        key = (state.crystal, state.angle_deg, tuple(np.ravel(state.deformations)))
        if self._key != key:
            self._catalog = crystal_guides(state.crystal, state.angle_deg, state.deformations)
            self._key = key
        return self._catalog

    def active(self):
        options = self.plot.owner.state.guides
        if options["enabled"]:
            for item in self.catalog():
                if item["family"] in options["families"][item["grain"]]:
                    yield item

    def refresh(self):
        options = self.plot.owner.state.guides
        self.traces = []
        anchor = self.plot._to_view(options["anchor"])
        for item in self.active():
            direction = self.plot._to_view(item["vector"])
            ends = self.plot._line_box_intersections(anchor, anchor + direction)
            if len(ends) == 2:
                self.traces.append((item["grain"], item[options["label"]], ends))
        if self.boundary_traces:
            points = self.plot.owner.state.selected_points
            anchor = self.plot._to_view(points[0]) if points else np.zeros(2)
            for grain, label, vector in self.boundary_traces:
                ends = self.plot._line_box_intersections(anchor, anchor + self.plot._to_view(vector))
                if len(ends) == 2:
                    self.traces.append((grain, label, ends))
        rect = self.plot.view_box.rect()
        if self._rect != rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.setVisible(bool(self.traces))
        self.update()

    def boundingRect(self):  # noqa: N802 - Qt virtual
        return QtCore.QRectF(self._rect)

    def _label_rect(self, ends, text, metrics, occupied):
        # Prefer opposite ends for the two grains. Try positions further along
        # the same line before omitting a label on a crowded or very short trace.
        width, height = metrics.horizontalAdvance(text) + 8, metrics.height() + 2
        bounds = self._rect.adjusted(4, 4, -4, -4)
        for t in (0, 1, .1, .9, .2, .8, .3, .7):
            point = ends[0] * (1 - t) + ends[1] * t
            left = max(bounds.left(), min(point.x() - width / 2, bounds.right() - width))
            top = max(bounds.top(), min(point.y() - height / 2, bounds.bottom() - height))
            box = QtCore.QRectF(left, top, width, height)
            if bounds.contains(box) and not any(box.intersects(other) for other in occupied):
                return box
        return None

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setClipRect(self._rect, QtCore.Qt.ClipOperation.IntersectClip)
        font = QtGui.QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        metrics = QtGui.QFontMetricsF(font)
        occupied = [
            self.mapRectFromItem(item, item.boundingRect())
            for item in (self.plot.legend, self.plot.reference_axes_item,
                         self.plot.vector_annotation, self.plot.manual_annotation)
            if item.isVisible()
        ]
        labels = []
        for grain, text, ends in self.traces:
            points = [self.plot.view_box.mapFromView(QtCore.QPointF(*point)) for point in ends]
            color = "#17212b" if grain is None else self.plot.owner.state.grain_colors[grain]
            ink = QtGui.QColor(color)
            ink.setAlpha(165)
            pen = pg.mkPen(ink, width=1.4, style=QtCore.Qt.PenStyle.DashLine)
            pen.setCosmetic(False)
            if grain is None:
                pen.setStyle(QtCore.Qt.PenStyle.DotLine)
            else:
                pen.setDashOffset(3 * grain)
            painter.setPen(pen)
            painter.drawLine(*points)
            rect = self._label_rect(points[::-1] if grain else points, text, metrics, occupied)
            if rect is not None:
                occupied.append(rect.adjusted(-2, -2, 2, 2))
                labels.append((color, rect, text))
        for color, rect, text in labels:
            painter.fillRect(rect, QtGui.QColor(255, 255, 255, 228))
            painter.setPen(QtGui.QColor(color))
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
