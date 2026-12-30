"""Define and index a tilt boundary without rotating either grain."""

import numpy as np

from ._qt import QtCore, QtWidgets
from ..boundary import boundary_options, index_boundary


def _selector():
    combo = QtWidgets.QComboBox()
    combo.setSizeAdjustPolicy(
        QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    return combo


def _note(text=""):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setObjectName("mutedLabel")
    label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    return label


class BoundaryPanel(QtWidgets.QWidget):
    """Candidate choices and overlays are transient. B1/B2 and Hmax are saved."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.preview_active = False
        self.options = []
        self.result = None
        self._geometry_key = self._index_key = None
        self.summary = _note()
        self.summary.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.mode = QtWidgets.QComboBox()
        for name, key in (("Pick GB", "pick"), ("From plane", "plane"),
                          ("Inclination", "inclination"), ("Two families", "families")):
            self.mode.addItem(name, key)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        layout.addWidget(self.mode)
        self.pick_hint = _note("Use Pick GB (R) above to select two visible atoms.")
        layout.addWidget(self.pick_hint)
        self.inputs = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.inputs)
        form.setContentsMargins(0, 0, 0, 0)
        self.grain = QtWidgets.QComboBox()
        self.grain.addItems(["G1", "G2"])
        self.grain.currentIndexChanged.connect(self._clear_preview)
        self.plane = QtWidgets.QLineEdit("0 0 1")
        self.inclination = QtWidgets.QDoubleSpinBox()
        self.inclination.setRange(-180, 180)
        self.inclination.setDecimals(8)
        self.inclination.setSuffix("°")
        self.inclination.setToolTip("Counterclockwise from analysis x, before display rotation")
        self.inclination.valueChanged.connect(self._clear_preview)
        self.family1 = QtWidgets.QLineEdit("111")
        self.family2 = QtWidgets.QLineEdit("331")
        for field in (self.plane, self.family1, self.family2):
            field.textChanged.connect(self._clear_preview)
            field.returnPressed.connect(self.preview)
        self.follows = QtWidgets.QComboBox()
        self.follows.addItems(["Bisector", "G1 plane", "G2 plane"])
        self.rows = [
            ("plane", "Grain", self.grain), ("plane", "Plane (h k l)", self.plane),
            ("inclination", "From analysis x", self.inclination),
            ("families", "G1 family", self.family1), ("families", "G2 family", self.family2),
            ("families", "GB follows", self.follows),
        ]
        for _, label, field in self.rows:
            form.addRow(label, field)
        self.hint = _note()
        form.addRow(self.hint)
        actions = QtWidgets.QHBoxLayout()
        self.preview_button = QtWidgets.QPushButton("Preview")
        self.preview_button.clicked.connect(self.preview)
        self.apply_button = QtWidgets.QPushButton("Apply GB")
        self.apply_button.clicked.connect(self._apply)
        actions.addWidget(self.preview_button)
        actions.addWidget(self.apply_button)
        form.addRow(actions)
        self.solutions = _selector()
        self.solutions.setAccessibleName("GB solutions")
        self.solutions.currentIndexChanged.connect(self._preview_choice)
        self.follows.currentIndexChanged.connect(self._preview_choice)
        form.addRow(self.solutions)
        self.message = _note()
        form.addRow(self.message)
        layout.addWidget(self.inputs)

        self.hmax = QtWidgets.QSpinBox()
        self.hmax.setRange(1, 48)
        self.hmax.setToolTip("Maximum absolute Miller index for the two independent plane searches")
        self.hmax.valueChanged.connect(self._set_max_index)
        limits = QtWidgets.QFormLayout()
        limits.addRow("Hmax", self.hmax)
        layout.addLayout(limits)
        self.overlays = QtWidgets.QWidget()
        traces = QtWidgets.QFormLayout(self.overlays)
        traces.setContentsMargins(0, 0, 0, 0)
        self.trace_selectors = [_selector(), _selector()]
        for grain, selector in enumerate(self.trace_selectors):
            selector.currentIndexChanged.connect(self._show_traces)
            traces.addRow(f"G{grain + 1} trace", selector)
        layout.addWidget(self.overlays)
        self._mode_changed()

    def _mode_changed(self):
        mode = self.mode.currentData()
        self.inputs.setVisible(mode != "pick")
        self.pick_hint.setVisible(mode == "pick")
        for key, _, field in self.rows:
            field.setVisible(mode == key)
            self.inputs.layout().labelForField(field).setVisible(mode == key)
        note = "Apply at B1 or the origin. B2 marks the chosen direction and may lie between atoms."
        if mode == "families":
            note += " Signed gap from G1 to G2. Bisector splits the mismatch equally."
        self.hint.setText(note)
        self._clear_preview()

    def _clear_preview(self):
        self.preview_active = False
        self.options = []
        self.solutions.clear()
        self.solutions.hide()
        self.apply_button.setEnabled(False)
        self.message.clear()
        self.message.hide()
        self._update_overlay()

    def preview(self):
        self._clear_preview()
        state = self.owner.state
        if self.owner.angle_preview_timer.isActive():
            self.owner._finish_angle_update()
        try:
            self.options = boundary_options(
                state.crystal, state.angle_deg, state.deformations, self.mode.currentData(),
                grain=self.grain.currentIndex(), plane=self.plane.text(),
                inclination=self.inclination.value(), family1=self.family1.text(),
                family2=self.family2.text(),
            )
        except ValueError as error:
            self.message.setText(str(error))
            self.message.show()
            return
        for item in self.options:
            self.solutions.addItem(item["label"])
        self.solutions.setVisible(bool(self.options))
        self.apply_button.setEnabled(bool(self.options))
        if not self.options:
            self.message.setText("No in-zone solution. Check the plane indices and both view axes.")
            self.message.show()
        self._preview_choice()

    def _preview_choice(self):
        self.preview_active = self.solutions.currentIndex() >= 0
        self._update_overlay()

    def _show_traces(self):
        self.preview_active = False
        self._update_overlay()

    def _chosen_vector(self, option):
        choice = self.follows.currentIndex() if self.mode.currentData() == "families" else 0
        return option["vectors"][choice - 1] if choice else option["middle"]

    def _apply(self):
        if self.owner.angle_preview_timer.isActive():
            self.owner._finish_angle_update()
        index = self.solutions.currentIndex()
        if index < 0:
            return
        vector = self._chosen_vector(self.options[index])
        state = self.owner.state
        start = state.selected_points[0].copy() if state.selected_points else np.zeros(2)
        state.selected_points = [start, start + np.asarray(vector)]
        # Keep the ranked list so other pairs can be compared at the same B1.
        self._show_traces()
        self.owner._set_mode("idle")
        self.owner.plot._draw_boundary(reference=True)
        self.owner._update_visible_points()
        self.owner._update_status("GB reference updated. Both lattices are unchanged.")

    def _set_max_index(self, value):
        self.owner.state.gb_max_index = value
        self.sync()

    def sync(self):
        state = self.owner.state
        geometry = (id(state), state.crystal, state.angle_deg, tuple(np.ravel(state.deformations)))
        if geometry != self._geometry_key:
            self._geometry_key = geometry
            self._clear_preview()
        with QtCore.QSignalBlocker(self.hmax):
            self.hmax.setValue(state.gb_max_index)
        key = (geometry, tuple(np.ravel(state.selected_points)), state.gb_max_index)
        if key == self._index_key:
            return
        self._index_key = key
        self.result = None
        ready = len(state.selected_points) == 2
        self.summary.setVisible(ready)
        if ready:
            try:
                self.result = index_boundary(state.crystal, state.angle_deg, state.deformations,
                                             state.selected_points, max_index=state.gb_max_index)
            except ValueError as error:
                self.summary.setText(str(error))
            else:
                self.summary.setText(self.result["summary"])
        self.overlays.setVisible(self.result is not None)
        for grain, selector in enumerate(self.trace_selectors):
            with QtCore.QSignalBlocker(selector):
                selector.clear()
                selector.addItem("Off")
                if self.result is not None:
                    for candidate in self.result["grains"][grain]["candidates"]:
                        selector.addItem(candidate["label"])
                selector.setEnabled(selector.count() > 1)
        self._update_overlay()

    def _update_overlay(self):
        traces = []
        index = self.solutions.currentIndex()
        if index >= 0 and self.preview_active:
            option = self.options[index]
            if self.mode.currentData() == "families":
                self.message.setText(f"Solution {index + 1} of {len(self.options)} · sorted by |gap|")
                self.message.show()
            for i, plane in enumerate(option["planes"]):
                grain = self.grain.currentIndex() if self.mode.currentData() == "plane" else i
                traces.append((grain, f"G{grain+1} {plane}", option["vectors"][i]))
            traces.append((None, "GB preview", self._chosen_vector(option)))
        elif self.result:
            for grain, selector in enumerate(self.trace_selectors):
                idx = selector.currentIndex() - 1
                if idx >= 0:
                    candidate = self.result["grains"][grain]["candidates"][idx]
                    traces.append((grain, candidate["plane"], candidate["vector"]))
        item = self.owner.plot.guide_item
        item.boundary_traces = traces
        item.refresh()
