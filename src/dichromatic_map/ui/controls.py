"""Control dock, reusable widgets and application theme.

ControlDock owns its widgets. Its owner coordinates user actions and results;
the control classes never generate atoms or own process pools.
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from ._qt import QtCore, QtGui, QtWidgets, pg
from .markers import marker_icon
from .boundary import BoundaryPanel
from .recurrence import RecurrencePanel
from .registry import RegistryPanel
from .primary import PrimaryPanel
from .secondary import SecondaryPanel
from ..appearance import (
    DEFAULT_GRAIN_COLORS,
    MAX_LAYER_SIZE_SCALE,
    MIN_LAYER_SIZE_SCALE,
    available_layer_symbols,
    default_layer_symbols,
)
from ..crystal import SUPPORTED_LATTICES, layer_name
from ..state import VIEW_SCALE_MIN, VIEW_SCALE_MAX, VIEW_SCALE_STOPS
from ..strain import DEFAULT_STRAIN_PERCENT
from ..matching import DEFAULT_LOCAL_DISTANCE
from ..guides import GUIDE_FAMILIES

if TYPE_CHECKING:
    from .window import DichromaticPatternWindow


APPLICATION_STYLESHEET = (
    Path(__file__).with_name("resources") / "theme.qss"
).read_text(encoding="utf-8")


class CollapsibleSection(QtWidgets.QWidget):
    """Compact control-dock section with an explicit expanded state."""

    def __init__(
        self,
        title: str,
        layout_type=QtWidgets.QVBoxLayout,
        expanded: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setObjectName("sectionToggle")
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.body = QtWidgets.QFrame()
        self.body.setObjectName("sectionBody")
        self.content_layout = layout_type(self.body)
        self.toggle.toggled.connect(self._set_expanded)
        outer.addWidget(self.toggle)
        outer.addWidget(self.body)
        self._set_expanded(expanded)

    def add_section(self, section):
        """Keep a programmatically opened subsection visible in this card."""
        self.content_layout.addWidget(section)
        section.toggle.toggled.connect(self._reveal_child)

    def _reveal_child(self, expanded):
        if expanded:
            self.toggle.setChecked(True)

    def _set_expanded(self, expanded: bool) -> None:
        self.toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow
            if expanded
            else QtCore.Qt.ArrowType.RightArrow
        )
        self.body.setVisible(expanded)

    def isExpanded(self) -> bool:  # noqa: N802 - match Qt naming
        return self.toggle.isChecked()


class CurrentPageTabWidget(QtWidgets.QTabWidget):
    """A tab widget whose height follows the page that is currently visible."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.currentChanged.connect(self._current_page_changed)

    def _height_for_current_page(self, base: QtCore.QSize, minimum=False):
        if self.count() == 0 or self.currentWidget() is None:
            return base
        hint_name = "minimumSizeHint" if minimum else "sizeHint"
        page_heights = [
            max(0, getattr(self.widget(index), hint_name)().height())
            for index in range(self.count())
        ]
        current_height = page_heights[self.currentIndex()]
        page = self.currentWidget()
        if page.hasHeightForWidth() and page.width() > 0:
            # Wrapped help text must fit the actual dock width. Otherwise Qt
            # can squeeze its label over the fixed-height layer-symbol list.
            current_height = max(current_height, page.heightForWidth(page.width()))
        chrome_height = max(0, base.height() - max(page_heights, default=0))
        result = QtCore.QSize(base)
        result.setHeight(chrome_height + current_height)
        return result

    def sizeHint(self):  # noqa: N802 - Qt override
        return self._height_for_current_page(super().sizeHint())

    def minimumSizeHint(self):  # noqa: N802 - Qt override
        return self._height_for_current_page(super().minimumSizeHint(), minimum=True)

    def syncCurrentPageGeometry(self) -> None:  # noqa: N802 - Qt-style helper
        self._current_page_changed(self.currentIndex())

    def _current_page_changed(self, current_index: int) -> None:
        for index in range(self.count()):
            page = self.widget(index)
            policy = page.sizePolicy()
            policy.setVerticalPolicy(
                QtWidgets.QSizePolicy.Policy.Preferred
                if index == current_index
                else QtWidgets.QSizePolicy.Policy.Ignored
            )
            page.setSizePolicy(policy)
        self.updateGeometry()
        QtCore.QTimer.singleShot(0, self._refresh_parent_layout)

    def _refresh_parent_layout(self) -> None:
        self.updateGeometry()
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().invalidate()
            parent.layout().activate()
            parent.updateGeometry()


def layer_marker_icon(grain: int, layer: int, size: int = 18, *, color=None, symbol=None) -> QtGui.QIcon:
    """Return the plotted marker, retaining the default-style helper interface."""
    if color is None:
        color = DEFAULT_GRAIN_COLORS[grain]
    if symbol is None:
        symbol = default_layer_symbols(layer + 1)[layer]
    return marker_icon(symbol, color, filled=grain == 0, size=size)


class ControlDock:
    """Own the control widgets and connect them to the window coordinator."""

    def __init__(self, owner: DichromaticPatternWindow):
        self.owner = owner

    def _create_control_dock(self) -> None:
        dock = QtWidgets.QDockWidget("Controls", self.owner)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setMinimumWidth(300)
        dock.setMaximumWidth(500)
        self.owner.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock)

        scroll = QtWidgets.QScrollArea()
        self.scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        panel = QtWidgets.QWidget()
        panel.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        scroll.setWidget(panel)
        dock.setWidget(scroll)

        self.heading = QtWidgets.QLabel()
        layout.addWidget(self.heading)

        crystal_box = QtWidgets.QGroupBox("CRYSTAL / AXIS")
        crystal_layout = QtWidgets.QFormLayout(crystal_box)
        crystal_layout.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.structure_combo, self.axis_combo, self.custom_axis_row, self.custom_axis_edit, \
            self.custom_axis_apply = self._grain_structure_widgets()
        crystal_layout.addRow("Structure", self.structure_combo)
        crystal_layout.addRow("View axis", self.axis_combo)
        crystal_layout.addRow(self.custom_axis_row)
        # Off by default; checking it only reveals grain 2's own controls.
        self.heterophase_check = QtWidgets.QCheckBox("Set G2 separately")
        self.heterophase_check.setToolTip(
            "Give G2 its own structure, view axis and a₀(G2)/a₀(G1), e.g. FCC/BCC. "
            "G2 starts as a copy of G1, so checking this alone changes nothing. "
            "Both axes lie along the common viewing direction; lengths stay in G1's a₀. "
            "Layers of different grains are unrelated, so atoms are matched as projected columns."
        )
        crystal_layout.addRow(self.heterophase_check)
        self.structure2_combo, self.axis2_combo, self.custom_axis2_row, self.custom_axis2_edit, \
            self.custom_axis2_apply = self._grain_structure_widgets()
        crystal_layout.addRow("G2 structure", self.structure2_combo)
        crystal_layout.addRow("G2 view axis", self.axis2_combo)
        crystal_layout.addRow(self.custom_axis2_row)
        self.lattice_ratio_spin = QtWidgets.QDoubleSpinBox()
        self.lattice_ratio_spin.setRange(0.001, 1000.0)
        self.lattice_ratio_spin.setDecimals(6)
        self.lattice_ratio_spin.setSingleStep(0.01)
        self.lattice_ratio_spin.setKeyboardTracking(False)
        self.lattice_ratio_spin.setToolTip(
            "Lattice constant of G2 divided by that of G1. Coordinates are in G1's a₀, "
            "so only this ratio changes the pattern; e.g. 2.87/3.59 = 0.7994 for "
            "α-Fe on γ-Fe."
        )
        crystal_layout.addRow("a₀(G2)/a₀(G1)", self.lattice_ratio_spin)
        self.crystal_layout = crystal_layout
        self._sync_crystal_controls()
        self.axis_error = QtWidgets.QLabel()
        self.axis_error.setStyleSheet("color: #b42318;")
        self.axis_error.setWordWrap(True)
        self.axis_error.hide()
        crystal_layout.addRow(self.axis_error)
        self.layer_info = QtWidgets.QLabel()
        self.layer_info.setWordWrap(True)
        self.layer_info.setObjectName("mutedLabel")
        crystal_layout.addRow(self.layer_info)
        self.layer_combo = QtWidgets.QComboBox()
        self._populate_layer_combo()
        self.axial_layer_label = QtWidgets.QLabel("Visible axial layers")
        crystal_layout.addRow(self.axial_layer_label, self.layer_combo)
        self.layer_combo.currentIndexChanged.connect(self.owner._on_layer_changed)
        for axis_combo, structure_combo, apply_button, edit in (
            (self.axis_combo, self.structure_combo, self.custom_axis_apply, self.custom_axis_edit),
            (self.axis2_combo, self.structure2_combo, self.custom_axis2_apply,
             self.custom_axis2_edit),
        ):
            axis_combo.currentIndexChanged.connect(self.owner._on_geometry_changed)
            structure_combo.currentIndexChanged.connect(
                lambda: self.owner._on_geometry_changed(apply_custom=True)
            )
            apply_button.clicked.connect(
                lambda: self.owner._on_geometry_changed(apply_custom=True)
            )
            edit.returnPressed.connect(
                lambda: self.owner._on_geometry_changed(apply_custom=True)
            )
        self.lattice_ratio_spin.valueChanged.connect(
            lambda: self.owner._on_geometry_changed(apply_custom=True)
        )
        self.heterophase_check.toggled.connect(self.owner._on_heterophase_toggled)
        layout.addWidget(crystal_box)

        self.interaction_section = CollapsibleSection(
            "GB / VECTOR", QtWidgets.QGridLayout, expanded=True
        )
        interaction_box = self.interaction_section
        interaction_layout = interaction_box.content_layout
        self.pick_gb_button = QtWidgets.QPushButton("Pick GB   R")
        self.vector_button = QtWidgets.QPushButton("Measure vector   V")
        self.vector_button.setToolTip(
            "Pick P1/P2 in either grain. Cross-grain picks show both G1 and G2 representations. "
            "Current (polar): actual components / a0 in the grain's polar-rotated orthonormal frame. "
            "Lattice [uvw]: coefficients in its deformed conventional basis; these can remain unchanged under strain."
        )
        self.pick_gb_button.setCheckable(True)
        self.vector_button.setCheckable(True)
        self.pick_gb_button.clicked.connect(self.owner._start_new_boundary)
        self.vector_button.clicked.connect(self.owner._start_vector_measurement)
        interaction_layout.addWidget(self.pick_gb_button, 0, 0)
        interaction_layout.addWidget(self.vector_button, 0, 1)

        self.full_button = QtWidgets.QPushButton("Full pattern   F")
        self.center_button = QtWidgets.QPushButton("Center view   C")
        self.first_bicrystal_button = QtWidgets.QPushButton("G1:L  /  G2:R")
        self.second_bicrystal_button = QtWidgets.QPushButton("G1:R  /  G2:L")
        self.full_button.clicked.connect(
            lambda: self.owner._set_region_states((True, True, True, True))
        )
        self.center_button.clicked.connect(self.owner._reset_view)
        self.first_bicrystal_button.clicked.connect(
            lambda: self.owner._set_region_states((True, False, False, True))
        )
        self.second_bicrystal_button.clicked.connect(
            lambda: self.owner._set_region_states((False, True, True, False))
        )
        interaction_layout.addWidget(self.full_button, 1, 0)
        interaction_layout.addWidget(self.center_button, 1, 1)
        interaction_layout.addWidget(self.first_bicrystal_button, 2, 0)
        interaction_layout.addWidget(self.second_bicrystal_button, 2, 1)
        layout.addWidget(interaction_box)

        self.layers_section = CollapsibleSection(
            "LAYERS", QtWidgets.QGridLayout, expanded=True
        )
        visibility_box = self.layers_section
        visibility_layout = visibility_box.content_layout
        self.region_checks: list[QtWidgets.QCheckBox] = []
        check_specs = (
            ("G1 · Left", self.owner.state.grain_colors[0]),
            ("G1 · Right", self.owner.state.grain_colors[0]),
            ("G2 · Left", self.owner.state.grain_colors[1]),
            ("G2 · Right", self.owner.state.grain_colors[1]),
        )
        for index, (label, color) in enumerate(check_specs):
            check = QtWidgets.QCheckBox(label)
            check.setChecked(True)
            check.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: 600; }}")
            check.stateChanged.connect(self.owner._update_visible_points)
            visibility_layout.addWidget(check, index // 2, index % 2)
            self.region_checks.append(check)
        layout.addWidget(visibility_box)

        self.orientation_section = CollapsibleSection(
            "ORIENTATION", QtWidgets.QVBoxLayout, expanded=True
        )
        orientation_box = self.orientation_section
        orientation_layout = orientation_box.content_layout
        self.import_session_button = QtWidgets.QPushButton("Import session…")
        self.import_session_button.setToolTip("Open a saved .dmap session, restoring its structure, selections and applied deformation.")
        self.import_session_button.clicked.connect(self.owner._choose_session_import_path)
        orientation_layout.addWidget(self.import_session_button)
        self.preset_label = QtWidgets.QLabel(
            "CSL preset" if self.owner.state.crystal.homophase else "Orientation relationship")
        orientation_layout.addWidget(self.preset_label)
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItem("Custom angle", None)
        for index, preset in enumerate(self.owner.state.presets):
            self.preset_combo.addItem(preset.label, index)
        self.preset_combo.currentIndexChanged.connect(self.owner._on_preset_changed)
        orientation_layout.addWidget(self.preset_combo)

        angle_row = QtWidgets.QHBoxLayout()
        angle_row.addWidget(QtWidgets.QLabel("Misorientation"))
        angle_row.addStretch(1)
        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(0.0, self.owner.state.angle_range.maximum_deg)
        self.angle_spin.setDecimals(2)
        self.angle_spin.setSingleStep(0.1)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setValue(self.owner.state.angle_deg)
        self.angle_spin.valueChanged.connect(self.owner._queue_angle_update)
        angle_row.addWidget(self.angle_spin)
        orientation_layout.addLayout(angle_row)

        self.angle_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.angle_slider.setRange(0, round(self.owner.state.angle_range.maximum_deg * 100))
        self.angle_slider.setSingleStep(1)
        self.angle_slider.setPageStep(100)
        self.angle_slider.setValue(round(self.owner.state.angle_deg * 100.0))
        self.angle_slider.valueChanged.connect(
            lambda value: self.owner._queue_angle_update(value / 100.0)
        )
        self.angle_slider.sliderReleased.connect(self.owner._finish_angle_update)
        orientation_layout.addWidget(self.angle_slider)
        self.angle_range_label = QtWidgets.QLabel()
        self.angle_range_label.setObjectName("mutedLabel")
        orientation_layout.addWidget(self.angle_range_label)
        self.angle_exact_label = QtWidgets.QLabel()
        self.angle_exact_label.setObjectName("mutedLabel")
        orientation_layout.addWidget(self.angle_exact_label)
        rotation_row = QtWidgets.QHBoxLayout()
        rotation_row.addWidget(QtWidgets.QLabel("Display rotation"))
        self.rotation_spin = QtWidgets.QDoubleSpinBox()
        self.rotation_spin.setRange(-180, 180)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.setSingleStep(1)
        self.rotation_spin.valueChanged.connect(self.owner._on_display_rotation)
        rotation_row.addWidget(self.rotation_spin)
        rotation_reset = QtWidgets.QToolButton()
        rotation_reset.setText("0°")
        rotation_reset.clicked.connect(lambda: self.owner._on_display_rotation(0.))
        rotation_row.addWidget(rotation_reset)
        orientation_layout.addLayout(rotation_row)
        self.rotation_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.rotation_slider.setRange(-1800, 1800)
        self.rotation_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.rotation_slider.setTickInterval(450)
        self.rotation_slider.setToolTip(
            "Rotate the displayed pattern only; misorientation, strain and Miller indices stay unchanged"
        )
        self.rotation_slider.valueChanged.connect(
            lambda value: self.owner._on_display_rotation(value / 10)
        )
        orientation_layout.addWidget(self.rotation_slider)
        layout.addWidget(orientation_box)

        self.view_section = CollapsibleSection(
            "VIEW", QtWidgets.QGridLayout, expanded=False
        )
        display_box = self.view_section
        display_layout = display_box.content_layout
        display_layout.addWidget(QtWidgets.QLabel("Field size"), 0, 0)
        self.view_scale_label = QtWidgets.QLabel(
            f"{self.owner.state.parameters.view_scale:.2f}×"
        )
        self.view_scale_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        display_layout.addWidget(self.view_scale_label, 0, 1)
        self.view_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.view_slider.setRange(
            round(VIEW_SCALE_MIN * 100.0), round(VIEW_SCALE_MAX * 100.0)
        )
        self.view_slider.setSingleStep(10)
        self.view_slider.setPageStep(50)
        self.view_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.view_slider.setTickInterval(50)
        self.view_slider.setValue(round(self.owner.state.parameters.view_scale * 100.0))
        self.view_slider.valueChanged.connect(self.owner._on_field_size_changed)
        display_layout.addWidget(self.view_slider, 1, 0, 1, 2)

        scale_stops_layout = QtWidgets.QGridLayout()
        scale_stops_layout.setSpacing(3)
        self.scale_stop_buttons: list[QtWidgets.QToolButton] = []
        for index, scale in enumerate(VIEW_SCALE_STOPS):
            button = QtWidgets.QToolButton()
            button.setText(f"{scale:g}×")
            button.setToolTip(f"Set field size to {scale:g}×")
            button.clicked.connect(
                lambda _checked=False, value=scale: self.view_slider.setValue(
                    round(value * 100.0)
                )
            )
            scale_stops_layout.addWidget(button, index // 3, index % 3)
            self.scale_stop_buttons.append(button)
        display_layout.addLayout(scale_stops_layout, 2, 0, 1, 2)

        self.axial_image_label = QtWidgets.QLabel("P2 axial image")
        display_layout.addWidget(self.axial_image_label, 3, 0)
        self.axial_spin = QtWidgets.QSpinBox()
        self.axial_spin.setRange(-4, 4)
        self.axial_spin.setPrefix("+")
        self.axial_spin.setValue(0)
        self.axial_spin.valueChanged.connect(self.owner._on_axial_repeat_changed)
        display_layout.addWidget(self.axial_spin, 3, 1)
        self.worker_label = QtWidgets.QLabel("CPU workers")
        display_layout.addWidget(self.worker_label, 4, 0)
        self.worker_spin = QtWidgets.QSpinBox()
        self.worker_spin.setRange(1, max(1, os.cpu_count() or 1))
        self.worker_spin.setValue(self.owner.compute.worker_count)
        self.worker_spin.setToolTip(
            "Upper limit for background computation. Large multilayer matches can use "
            "additional workers; small tasks use fewer. Set 1 if process creation is restricted."
        )
        self.worker_spin.valueChanged.connect(self.owner._on_worker_count_changed)
        display_layout.addWidget(self.worker_spin, 4, 1)
        self.cell_check = QtWidgets.QCheckBox("Show automatic cell")
        self.cell_check.setChecked(True)
        self.cell_check.setToolTip(
            "Exact or fitted common translation cell, not a GB structural unit"
        )
        self.cell_check.toggled.connect(self.owner.plot._update_common_cell)
        self.cell_check.toggled.connect(self.owner.plot._rebuild_legend)
        display_layout.addWidget(self.cell_check, 5, 0)
        self.cell_fit_button = QtWidgets.QPushButton("Fit cell")
        self.cell_fit_button.setToolTip("Fit the exact or strained common cell in view")
        self.cell_fit_button.clicked.connect(self.owner._fit_near_cell)
        display_layout.addWidget(self.cell_fit_button, 5, 1)
        layout.addWidget(display_box)

        # Keep crystallographic controls together at the top. Layer visibility,
        # GB-side clipping, vector-only options, and view scaling each have a
        # separate scope and should not share a generic display panel.
        layout.removeWidget(crystal_box)
        orientation_layout.insertWidget(0, crystal_box)

        crystal_layout.removeWidget(self.layer_info)
        crystal_layout.removeWidget(self.axial_layer_label)
        crystal_layout.removeWidget(self.layer_combo)
        self.axial_layer_label.hide()
        self.layer_combo.hide()
        visibility_layout.addWidget(self.layer_info, 0, 0, 1, 2)
        layer_buttons = QtWidgets.QHBoxLayout()
        self.all_layers_button = QtWidgets.QPushButton("All layers")
        self.no_layers_button = QtWidgets.QPushButton("No layers")
        self.all_layers_button.clicked.connect(
            lambda: self.owner._set_all_layers_visible(True)
        )
        self.no_layers_button.clicked.connect(
            lambda: self.owner._set_all_layers_visible(False)
        )
        layer_buttons.addWidget(self.all_layers_button)
        layer_buttons.addWidget(self.no_layers_button)
        visibility_layout.addLayout(layer_buttons, 1, 0, 1, 2)
        self.axial_layer_checks_widget = QtWidgets.QWidget()
        self.axial_layer_checks_layout = QtWidgets.QGridLayout(
            self.axial_layer_checks_widget
        )
        self.axial_layer_checks_layout.setContentsMargins(0, 0, 0, 0)
        self.axial_layer_scroll = QtWidgets.QScrollArea()
        self.axial_layer_scroll.setWidgetResizable(True)
        self.axial_layer_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.axial_layer_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.axial_layer_scroll.setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.axial_layer_scroll.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.axial_layer_scroll.setWidget(self.axial_layer_checks_widget)
        visibility_layout.addWidget(self.axial_layer_scroll, 2, 0, 1, 2)
        self.grain_layer_checks: list[list[QtWidgets.QCheckBox]] = [[], []]
        # Compatibility toggles preserve the former one-checkbox-per-layer
        # programmatic interface. The visible controls below are per grain.
        self.layer_checks: list[QtWidgets.QCheckBox] = []
        self._rebuild_layer_checks()

        self.gb_region_widget = QtWidgets.QWidget()
        gb_region_layout = QtWidgets.QVBoxLayout(self.gb_region_widget)
        gb_region_layout.setContentsMargins(0, 7, 0, 0)
        gb_region_layout.setSpacing(6)
        gb_region_layout.addWidget(QtWidgets.QLabel("GB side visibility"))
        gb_checks_layout = QtWidgets.QGridLayout()
        for index, check in enumerate(self.region_checks):
            visibility_layout.removeWidget(check)
            gb_checks_layout.addWidget(check, index // 2, index % 2)
        gb_region_layout.addLayout(gb_checks_layout)
        gb_presets_layout = QtWidgets.QGridLayout()
        for button in (
            self.full_button,
            self.first_bicrystal_button,
            self.second_bicrystal_button,
        ):
            interaction_layout.removeWidget(button)
        self.full_button.setText("Show all sides   F")
        gb_presets_layout.addWidget(self.full_button, 0, 0, 1, 2)
        gb_presets_layout.addWidget(self.first_bicrystal_button, 1, 0)
        gb_presets_layout.addWidget(self.second_bicrystal_button, 1, 1)
        gb_region_layout.addLayout(gb_presets_layout)
        interaction_layout.addWidget(self.gb_region_widget, 1, 0, 1, 2)

        self.vector_options_widget = QtWidgets.QWidget()
        vector_options_layout = QtWidgets.QFormLayout(self.vector_options_widget)
        vector_options_layout.setContentsMargins(0, 7, 0, 0)
        display_layout.removeWidget(self.axial_image_label)
        display_layout.removeWidget(self.axial_spin)
        self.axial_image_label.setText("P2 axial periodic image")
        axial_help = (
            "Vector readout only: choose which periodic atom along the viewing axis "
            "the projected P2 column represents. This does not add thickness, duplicate "
            "the structure, or change plotted atoms."
        )
        self.axial_image_label.setToolTip(axial_help)
        self.axial_spin.setToolTip(axial_help)
        vector_options_layout.addRow(self.axial_image_label, self.axial_spin)
        interaction_layout.addWidget(self.vector_options_widget, 2, 0, 1, 2)
        self.gb_planes_section = CollapsibleSection("GB planes", expanded=False)
        self.gb_planes = BoundaryPanel(self.owner)
        self.gb_planes_section.content_layout.addWidget(self.gb_planes)
        interaction_layout.addWidget(self.gb_planes.summary, 3, 0, 1, 2)
        interaction_layout.addWidget(self.gb_planes_section, 4, 0, 1, 2)
        self.experimental_section = CollapsibleSection("EXPERIMENTAL", expanded=False)
        self.experimental_overlay_check = QtWidgets.QCheckBox("Show experimental overlays")
        self.experimental_overlay_check.setChecked(True)
        self.experimental_overlay_check.setToolTip(
            "Show or hide repeat vectors, symmetry cells, registry, plane crossings, "
            "E(L) reference markers and translation selections. Keeps analysis and manual cells."
        )
        self.experimental_overlay_check.toggled.connect(self.owner.plot.set_experimental_overlays_visible)
        self.experimental_section.content_layout.addWidget(self.experimental_overlay_check)
        self.gb_periodicity_section = CollapsibleSection("A · GB periodicity", expanded=False)
        self.gb_periodicity = RecurrencePanel(self.owner)
        self.gb_periodicity_section.content_layout.addWidget(self.gb_periodicity)
        self.experimental_section.add_section(self.gb_periodicity_section)
        self.registry_section = CollapsibleSection("B · Local registry", expanded=False)
        self.registry = RegistryPanel(self.owner)
        self.registry_section.content_layout.addWidget(self.registry)
        self.experimental_section.add_section(self.registry_section)
        self.primary_section = CollapsibleSection("C1 · Primary", expanded=False)
        self.primary = PrimaryPanel(self.owner)
        self.primary_section.content_layout.addWidget(self.primary)
        self.experimental_section.add_section(self.primary_section)
        self.secondary_section = CollapsibleSection("C2 · Secondary", expanded=False)
        self.secondary = SecondaryPanel(self.owner)
        self.secondary_section.content_layout.addWidget(self.secondary)
        self.experimental_section.add_section(self.secondary_section)

        interaction_layout.removeWidget(self.center_button)
        display_layout.addWidget(self.center_button, 3, 0, 1, 2)
        display_layout.removeWidget(self.cell_check)
        display_layout.removeWidget(self.cell_fit_button)
        self.cell_check.setText("Automatic common cell")
        self.cell_check.setChecked(False)
        self.owner.plot._rebuild_legend()
        visibility_layout.addWidget(self.cell_check, 3, 0)
        visibility_layout.addWidget(self.cell_fit_button, 3, 1)

        display_layout.removeWidget(self.worker_label)
        display_layout.removeWidget(self.worker_spin)
        self.reference_axes_check = QtWidgets.QCheckBox("Grain reference axes")
        self.reference_axes_check.setChecked(self.owner.state.show_reference_axes)
        self.reference_axes_check.setToolTip(
            "Show G1 and G2 crystal directions in the selected grain colors at the lower left. "
            "The perpendicular reference axes follow each grain's polar rotation under strain."
        )
        self.reference_axes_check.toggled.connect(self.owner._on_reference_axes_toggled)
        display_layout.addWidget(self.reference_axes_check, 4, 0, 1, 2)
        self.performance_section = CollapsibleSection(
            "PERFORMANCE", QtWidgets.QFormLayout, expanded=False
        )
        self.performance_section.content_layout.addRow(
            self.worker_label, self.worker_spin
        )
        layout.addWidget(self.performance_section)

        # Keep the orientation, guides and layer controls together, with the
        # card height determined by the active page.
        for section in (
            orientation_box,
            visibility_box,
            interaction_box,
            display_box,
            self.performance_section,
        ):
            layout.removeWidget(section)
        self.orientation_layers_tabs = CurrentPageTabWidget()
        self.orientation_layers_tabs.setObjectName("controlTabs")
        self.orientation_layers_tabs.tabBar().setObjectName("orientationTabs")
        self.orientation_layers_tabs.addTab(orientation_box.body, "ORIENTATION")
        guide_index = self.orientation_layers_tabs.addTab(self._create_guide_panel(), "GUIDES")
        self.orientation_layers_tabs.setTabToolTip(guide_index, "Crystal guides")
        self.orientation_layers_tabs.addTab(visibility_box.body, "LAYERS")
        self.orientation_layers_tabs.setCurrentIndex(0)
        self.orientation_layers_tabs.syncCurrentPageGeometry()
        layout.insertWidget(1, self.orientation_layers_tabs)
        layout.insertWidget(2, interaction_box)

        self.view_performance_section = CollapsibleSection(
            "VIEW / PERFORMANCE", QtWidgets.QVBoxLayout, expanded=False
        )
        self.view_performance_tabs = CurrentPageTabWidget()
        self.view_performance_tabs.setObjectName("controlTabs")
        self.view_performance_tabs.addTab(display_box.body, "VIEW")
        self.view_performance_tabs.addTab(self.performance_section.body, "PERFORMANCE")
        self.view_performance_tabs.addTab(self._create_appearance_panel(), "APPEARANCE")
        self.view_performance_tabs.syncCurrentPageGeometry()
        self.view_performance_section.content_layout.addWidget(
            self.view_performance_tabs
        )
        layout.insertWidget(3, self.view_performance_section)
        orientation_box.deleteLater()
        visibility_box.deleteLater()
        display_box.deleteLater()
        self.performance_section.deleteLater()
        self.owner._sync_context_controls()

        self.manual_section = CollapsibleSection(
            "MANUAL COMMON CELL", QtWidgets.QVBoxLayout, expanded=False
        )
        manual_box = self.manual_section
        manual_layout = manual_box.content_layout
        self.manual_pick_button = QtWidgets.QPushButton("Pick 4 CSL vertices   M")
        self.manual_pick_button.setCheckable(True)
        self.manual_pick_button.clicked.connect(self.owner._start_manual_cell)
        manual_layout.addWidget(self.manual_pick_button)
        manual_help = QtWidgets.QLabel(
            "Pick same-layer/symbol CSL or near-pair sites around the perimeter. "
            "Complete by symmetry after 2 vertices, or close a parallelogram after 3. "
            "G1/G2 cells use their own atom vertices; count the picked layer only."
        )
        manual_help.setWordWrap(True)
        manual_help.setObjectName("mutedLabel")
        manual_layout.addWidget(manual_help)
        manual_actions = QtWidgets.QHBoxLayout()
        self.manual_undo_button = QtWidgets.QPushButton("Undo vertex")
        self.manual_undo_button.clicked.connect(self.owner._undo_manual_vertex)
        self.manual_clear_button = QtWidgets.QPushButton("Clear")
        self.manual_clear_button.clicked.connect(self.owner._clear_manual_cell)
        self.manual_fit_button = QtWidgets.QPushButton("Fit")
        self.manual_fit_button.setEnabled(False)
        self.manual_fit_button.clicked.connect(self.owner._fit_manual_cell)
        for button in (
            self.manual_undo_button,
            self.manual_clear_button,
            self.manual_fit_button,
        ):
            manual_actions.addWidget(button)
        manual_layout.addLayout(manual_actions)
        self.manual_complete_button = QtWidgets.QPushButton("Complete by symmetry…")
        self.manual_complete_button.setEnabled(False)
        self.manual_complete_button.setToolTip(
            "Preview same-layer cell candidates from two paired vertices, or complete a parallelogram "
            "from three. Generated vertices may exceed the local distance cutoff. "
            "Candidates are checked against the selected-cell strain and rotation limits."
        )
        self.manual_complete_button.clicked.connect(self.owner._complete_manual_cell)
        manual_layout.addWidget(self.manual_complete_button)
        self.manual_visible_check = QtWidgets.QCheckBox(
            "Apply GB side visibility to counts"
        )
        self.manual_visible_check.setToolTip(
            "Counts always use the vertices' layer. Optionally apply G1/G2 side switches; the Layers display checkboxes never change the counted layer."
        )
        self.manual_visible_check.toggled.connect(self.owner._queue_manual_count)
        manual_layout.addWidget(self.manual_visible_check)
        self.manual_info = QtWidgets.QPlainTextEdit()
        self.manual_info.setReadOnly(True)
        self.manual_info.setMinimumHeight(125)
        self.manual_info.setMaximumHeight(190)
        self.manual_info.setPlainText(
            "No manual cell. Pick one layer; each grain is counted inside its own four actual atom vertices. Periodicity is not assumed."
        )
        manual_layout.addWidget(self.manual_info)
        self.manual_strain_button = QtWidgets.QPushButton(
            "Apply bulk strain to selected cell"
        )
        self.manual_strain_button.setEnabled(False)
        self.manual_strain_button.clicked.connect(self.owner._toggle_manual_strain)
        self.manual_strain_button.setToolTip(
            "Available after selecting four same-layer vertices in Local matching, including at least one near or generated pair. "
            "Align all four pairs by bulk strain and bounded small rotations, then recompute exact CSL."
        )
        manual_layout.addWidget(self.manual_strain_button)
        manual_strain_form = QtWidgets.QFormLayout()
        self.manual_strain_limit = QtWidgets.QDoubleSpinBox()
        self.manual_strain_limit.setRange(0.01, 10.0)
        self.manual_strain_limit.setDecimals(3)
        self.manual_strain_limit.setValue(DEFAULT_STRAIN_PERCENT)
        self.manual_strain_limit.setSuffix(" %")
        self.manual_strain_limit.setSingleStep(0.1)
        self.manual_strain_limit.setEnabled(False)
        manual_strain_form.addRow(
            "Selected-cell strain limit", self.manual_strain_limit
        )
        self.manual_rotation_limit = QtWidgets.QDoubleSpinBox()
        self.manual_rotation_limit.setRange(0, 5.0)
        self.manual_rotation_limit.setDecimals(3)
        self.manual_rotation_limit.setValue(1.0)
        self.manual_rotation_limit.setSuffix("°")
        self.manual_rotation_limit.setSingleStep(0.1)
        self.manual_rotation_limit.setEnabled(False)
        self.manual_rotation_limit.setToolTip(
            "Maximum polar rigid rotation per grain, separate from strain. 0° restricts the fit to pure symmetric strain."
        )
        manual_strain_form.addRow("Rotation limit / grain", self.manual_rotation_limit)
        manual_layout.addLayout(manual_strain_form)
        self.manual_strain_note = QtWidgets.QLabel(
            "Select a local near-CSL cell first. Both grains share the strain; no individual atoms are snapped."
        )
        self.manual_strain_note.setWordWrap(True)
        self.manual_strain_note.setObjectName("mutedLabel")
        manual_layout.addWidget(self.manual_strain_note)
        self.manual_strain_details = QtWidgets.QPlainTextEdit()
        self.manual_strain_details.setObjectName("manualStrainDetails")
        self.manual_strain_details.setAccessibleName(
            "Selected-cell strain and rotation details"
        )
        self.manual_strain_details.setReadOnly(True)
        self.manual_strain_details.setMinimumHeight(220)
        self.manual_strain_details.setMaximumHeight(320)
        self.manual_strain_details.hide()
        manual_layout.addWidget(self.manual_strain_details)
        layout.addWidget(manual_box)

        self.near_section = CollapsibleSection(
            "NEAR-CSL", QtWidgets.QVBoxLayout, expanded=False
        )
        near_box = self.near_section
        near_layout = near_box.content_layout
        self.restore_imported_button = QtWidgets.QPushButton("Restore unstrained lattices")
        self.restore_imported_button.clicked.connect(self.owner._restore_imported_cell)
        near_layout.addWidget(self.restore_imported_button)
        self.near_button = QtWidgets.QPushButton("Enable Near-CSL")
        self.near_button.setCheckable(True)
        self.near_button.toggled.connect(self.owner._toggle_near)
        near_layout.addWidget(self.near_button)
        near_form = QtWidgets.QFormLayout()
        self.near_form = near_form
        self.local_distance_spin = QtWidgets.QDoubleSpinBox()
        self.local_distance_spin.setDecimals(4)
        self.local_distance_spin.setRange(0.0001, 0.5)
        self.local_distance_spin.setSingleStep(0.01)
        self.local_distance_spin.setValue(DEFAULT_LOCAL_DISTANCE)
        self.local_distance_spin.setSuffix(" a₀")
        self.local_distance_spin.setToolTip(
            "Maximum pair separation d, not strain. A midpoint alignment would move each atom by d/2. "
            "Adjust while picking cell vertices; already selected atom pairs are preserved."
        )
        self.local_distance_spin.setEnabled(False)
        self.local_distance_spin.valueChanged.connect(self.owner._queue_local_matching)
        self.local_distance_spin.valueChanged.connect(self.gb_periodicity.symmetry.refresh_cutoff)
        near_form.addRow("Local pair distance", self.local_distance_spin)
        near_layout.addLayout(near_form)
        self.near_info = QtWidgets.QPlainTextEdit()
        self.near_info.setReadOnly(True)
        self.near_info.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        )
        self.near_info.setMinimumHeight(175)
        self.near_info.setPlainText(
            "Off. Enable Near-CSL to mark local mutual nearest pairs without moving atoms."
        )
        near_layout.addWidget(self.near_info)
        layout.addWidget(near_box)

        # Near-CSL precedes the manual-cell workflow; both start collapsed.
        layout.removeWidget(near_box)
        layout.removeWidget(manual_box)
        layout.insertWidget(4, near_box)
        layout.insertWidget(5, manual_box)

        self.translation_section = CollapsibleSection(
            "Translation", QtWidgets.QVBoxLayout, expanded=False
        )
        translation_layout = self.translation_section.content_layout
        translation_form = QtWidgets.QFormLayout()
        translation_form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.translation_grain_combo = QtWidgets.QComboBox()
        self.translation_grain_combo.addItem("G1", 0)
        self.translation_grain_combo.addItem("G2", 1)
        translation_form.addRow("Move grain", self.translation_grain_combo)
        self.translation_dx_spin = QtWidgets.QDoubleSpinBox()
        self.translation_dy_spin = QtWidgets.QDoubleSpinBox()
        for label, spin in (("Shift x / a₀", self.translation_dx_spin),
                            ("Shift y / a₀", self.translation_dy_spin)):
            spin.setRange(-100_000_000, 100_000_000)
            spin.setDecimals(8)
            spin.setSingleStep(0.1)
            translation_form.addRow(label, spin)
        self.translation_vector_button = QtWidgets.QPushButton("Use measured vector P1 → P2")
        self.translation_vector_button.setToolTip(
            "Copy the measured vector's direction and planar length in physical model axes."
        )
        translation_form.addRow(self.translation_vector_button)
        self.translation_vector_length_spin = QtWidgets.QDoubleSpinBox()
        self.translation_vector_length_spin.setRange(-100_000_000, 100_000_000)
        self.translation_vector_length_spin.setDecimals(8)
        self.translation_vector_length_spin.setSingleStep(0.1)
        self.translation_vector_length_spin.setEnabled(False)
        self.translation_vector_length_spin.setToolTip(
            "Planar length / a₀ along the copied P1 → P2 direction; negative values reverse it. "
            "The axial periodic image does not change this planar shift."
        )
        translation_form.addRow("Vector length / a₀", self.translation_vector_length_spin)
        translation_layout.addLayout(translation_form)
        translation_help = QtWidgets.QLabel(
            "Offsets are absolute from the grain or selected region's starting position; "
            "reapplying the same values does not add another shift. All axial layers move, "
            "including hidden atoms. Drag a rectangle or click two opposite corners; Esc "
            "cancels. Coordinates follow model axes, independent of display rotation. "
            "Changing the lattice, axis or angle clears moves."
        )
        translation_help.setWordWrap(True)
        translation_help.setObjectName("mutedLabel")
        translation_layout.addWidget(translation_help)
        translation_buttons = QtWidgets.QFormLayout()
        translation_buttons.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.translation_whole_button = QtWidgets.QPushButton("Set whole-grain shift")
        self.translation_select_button = QtWidgets.QPushButton("Select rectangle")
        self.translation_select_button.setCheckable(True)
        self.translation_region_button = QtWidgets.QPushButton("Set rectangle shift")
        self.translation_clear_button = QtWidgets.QPushButton("Clear selection")
        self.translation_undo_button = QtWidgets.QPushButton("Undo last move")
        self.translation_reset_button = QtWidgets.QPushButton("Reset all moves")
        first_width = self.translation_whole_button.sizeHint().width()
        self.translation_region_button.setMinimumWidth(first_width)
        self.translation_undo_button.setMinimumWidth(first_width)
        translation_buttons.addRow(self.translation_whole_button, self.translation_select_button)
        translation_buttons.addRow(self.translation_region_button, self.translation_clear_button)
        translation_buttons.addRow(self.translation_undo_button, self.translation_reset_button)
        translation_layout.addLayout(translation_buttons)
        self.translation_status = QtWidgets.QLabel()
        self.translation_status.setWordWrap(True)
        translation_layout.addWidget(self.translation_status)
        self.translation_whole_button.clicked.connect(lambda: self.owner._apply_translation(False))
        self.translation_select_button.clicked.connect(self.owner._start_translation_selection)
        self.translation_region_button.clicked.connect(lambda: self.owner._apply_translation(True))
        self.translation_clear_button.clicked.connect(self.owner._cancel_interaction)
        self.translation_undo_button.clicked.connect(self.owner._undo_translation)
        self.translation_reset_button.clicked.connect(self.owner._reset_translations)
        self.translation_grain_combo.currentIndexChanged.connect(self.owner._on_translation_grain_changed)
        self.translation_vector_button.clicked.connect(self.owner._use_translation_vector)
        self.translation_vector_length_spin.valueChanged.connect(self.owner._on_translation_vector_length)
        self.translation_dx_spin.valueChanged.connect(self.owner._on_translation_components_changed)
        self.translation_dy_spin.valueChanged.connect(self.owner._on_translation_components_changed)
        self.experimental_section.add_section(self.translation_section)
        self.owner._sync_translation_controls()

        layout.addWidget(self.experimental_section)

        self.status_label = QtWidgets.QLabel()
        self.status_label.setObjectName("statusCard")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(112)
        layout.addWidget(self.status_label)

        self.clean_export_check = QtWidgets.QCheckBox("Clean PNG (atoms only)")
        self.clean_export_check.setToolTip(
            "Export only visible grain atoms with their current colors, symbols and sizes. "
            "Hide annotations, reference axes, legend, grid, axes and analysis overlays in the PNG."
        )
        layout.addWidget(self.clean_export_check)
        self.export_background_check = QtWidgets.QCheckBox("White background (atoms only)")
        self.export_background_check.setChecked(True)
        self.export_background_check.setToolTip(
            "Use a pure white background for clean PNG and SVG exports. "
            "Uncheck for transparent background; only the visible atoms are exported."
        )
        layout.addWidget(self.export_background_check)
        export_row = QtWidgets.QHBoxLayout()
        self.export_button = QtWidgets.QPushButton("Export PNG…")
        self.export_button.setToolTip("Export plot as PNG")
        self.export_button.clicked.connect(self.owner._choose_export_path)
        self.export_svg_button = QtWidgets.QPushButton("Export SVG…")
        self.export_svg_button.setToolTip("Export only visible atoms as editable vector paths")
        self.export_svg_button.clicked.connect(self.owner._choose_svg_export_path)
        self.save_session_button = QtWidgets.QPushButton("Save session…")
        self.save_session_button.setToolTip("Save a .dmap file with restorable state and count, vector and strain CSV tables.")
        self.save_session_button.clicked.connect(self.owner._choose_session_save_path)
        export_row.addWidget(self.export_button)
        export_row.addWidget(self.export_svg_button)
        layout.addLayout(export_row)
        layout.addWidget(self.save_session_button)
        layout.addStretch(1)
        self.owner._sync_near_controls()
        self.owner._sync_angle_controls()
        self.owner.resizeDocks([dock], [400], QtCore.Qt.Orientation.Horizontal)

    def _grain_structure_widgets(self):
        """Lattice and axis selectors with a custom [h k l] row, for one grain."""
        structure = QtWidgets.QComboBox()
        for lattice in SUPPORTED_LATTICES:
            structure.addItem(lattice, lattice)
        axis = QtWidgets.QComboBox()
        for key in ("100", "110", "111", "112"):
            axis.addItem(f"⟨{key}⟩", key)
        axis.addItem("Custom [h k l]", None)
        row = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        edit = QtWidgets.QLineEdit()
        edit.setPlaceholderText("e.g. 1 -1 3")
        edit.setToolTip("Integer [h k l]; separate signed or multi-digit indices with spaces.")
        apply_button = QtWidgets.QPushButton("Apply axis")
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(apply_button)
        return structure, axis, row, edit, apply_button

    def _sync_crystal_controls(self):
        """Show the state's two grains without emitting change signals."""
        state = self.owner.state
        heterophase = not state.crystal.homophase
        widgets = (
            self.structure_combo, self.axis_combo, self.structure2_combo, self.axis2_combo,
            self.heterophase_check, self.lattice_ratio_spin,
        )
        blockers = [QtCore.QSignalBlocker(widget) for widget in widgets]
        for structure, axis, row, edit, geometry in (
            (self.structure_combo, self.axis_combo, self.custom_axis_row,
             self.custom_axis_edit, state.geometries[0]),
            (self.structure2_combo, self.axis2_combo, self.custom_axis2_row,
             self.custom_axis2_edit, state.geometries[1]),
        ):
            structure.setCurrentIndex(structure.findData(geometry.lattice))
            index = axis.findData(geometry.axis)
            axis.setCurrentIndex(index if index >= 0 else axis.findData(None))
            edit.setText(" ".join(map(str, geometry.axis_indices)))
            row.setVisible(index < 0)
        self.lattice_ratio_spin.setValue(state.crystal.scale)
        self.heterophase_check.setChecked(heterophase)
        del blockers
        self._sync_heterophase_rows()

    def _sync_heterophase_rows(self):
        heterophase = self.heterophase_check.isChecked()
        layout = self.crystal_layout
        for widget in (self.structure2_combo, self.axis2_combo, self.lattice_ratio_spin):
            widget.setVisible(heterophase)
            layout.labelForField(widget).setVisible(heterophase)
        self.custom_axis2_row.setVisible(heterophase and self.axis2_combo.currentData() is None)
        layout.labelForField(self.structure_combo).setText(
            "G1 structure" if heterophase else "Structure")
        layout.labelForField(self.axis_combo).setText(
            "G1 view axis" if heterophase else "View axis")

    def _populate_layer_combo(self):
        state = self.owner.state
        with QtCore.QSignalBlocker(self.layer_combo):
            self.layer_combo.clear()
            self.layer_combo.addItem("All layers", -1)
            for layer in range(state.layer_count):
                self.layer_combo.addItem(
                    f"{layer_name(layer)} · z/a₀ = {layer*state.geometry.layer_spacing:.6g}"
                    if state.crystal.homophase else layer_name(layer),
                    layer,
                )
            self.layer_combo.setCurrentIndex(state.selected_layer + 1)

    def _create_guide_panel(self):
        panel = QtWidgets.QGroupBox("Crystal guides")
        layout = QtWidgets.QVBoxLayout(panel)
        self.guide_check = QtWidgets.QCheckBox("Show guides")
        self.guide_check.toggled.connect(self.owner._on_guide_options)
        layout.addWidget(self.guide_check)
        grid = QtWidgets.QGridLayout()
        for col, text in enumerate(("Plane family", "G1", "G2")):
            grid.addWidget(QtWidgets.QLabel(text), 0, col)
        self.guide_checks = [{}, {}]
        for row, family in enumerate(GUIDE_FAMILIES, 1):
            title = "{" + family + "}"
            grid.addWidget(QtWidgets.QLabel(title), row, 0)
            for grain, checks in enumerate(self.guide_checks):
                check = QtWidgets.QCheckBox()
                check.setAccessibleName(f"G{grain+1} {title} crystal traces")
                # Preserve family choices across axis changes, but distinguish
                # checked, out-of-zone families even on low-contrast Qt themes.
                fade = QtWidgets.QGraphicsOpacityEffect(check)
                fade.setOpacity(.3)
                check.setGraphicsEffect(fade)
                check.toggled.connect(self.owner._on_guide_options)
                checks[family] = check
                grid.addWidget(check, row, grain + 1)
        layout.addLayout(grid)
        self.guide_label_combo = QtWidgets.QComboBox()
        self.guide_label_combo.addItem("Plane (hkl)", "plane")
        self.guide_label_combo.addItem("Direction [uvw]", "direction")
        self.guide_label_combo.currentIndexChanged.connect(self.owner._on_guide_options)
        labels = QtWidgets.QFormLayout()
        labels.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        labels.addRow("Labels", self.guide_label_combo)
        layout.addLayout(labels)
        anchor = QtWidgets.QHBoxLayout()
        self.guide_pick_button = QtWidgets.QPushButton("Pick point")
        self.guide_pick_button.setCheckable(True)
        self.guide_pick_button.setToolTip("Click a visible atom to snap to it, or click an empty position.")
        self.guide_pick_button.clicked.connect(self.owner._pick_guide_anchor)
        self.guide_origin_button = QtWidgets.QPushButton("Origin")
        self.guide_origin_button.clicked.connect(lambda: self.owner._set_guide_anchor([0., 0.]))
        anchor.addWidget(self.guide_pick_button)
        anchor.addWidget(self.guide_origin_button)
        layout.addLayout(anchor)
        self.guide_anchor_label = QtWidgets.QLabel()
        self.guide_anchor_label.setWordWrap(True)
        self.guide_anchor_label.setObjectName("mutedLabel")
        layout.addWidget(self.guide_anchor_label)
        self.guide_align_combo = QtWidgets.QComboBox()
        self.guide_align_combo.setPlaceholderText("Show guides or pick GB")
        self.guide_align_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        target = QtWidgets.QFormLayout()
        target.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        target.addRow("Align", self.guide_align_combo)
        layout.addLayout(target)
        buttons = QtWidgets.QHBoxLayout()
        self.guide_horizontal_button = QtWidgets.QPushButton("Horizontal")
        self.guide_vertical_button = QtWidgets.QPushButton("Vertical")
        for button, angle in ((self.guide_horizontal_button, 0), (self.guide_vertical_button, 90)):
            button.clicked.connect(lambda _checked=False, a=angle: self.owner._align_guide(a))
            button.setToolTip("Rotate the view only, preserving the physical center and misorientation.")
            buttons.addWidget(button)
        layout.addLayout(buttons)
        return panel

    def _sync_alignment_targets(self):
        targets = self.owner._alignment_targets()
        options = self.owner.state.guides
        x, y = options["anchor"]
        note = f"Anchor (x, y) / a₀ = ({x:.5g}, {y:.5g}) · analysis frame"
        if options["enabled"] and not targets.keys() - {"GB"}:
            note += "\nSelect a family containing the view axis."
        self.guide_anchor_label.setText(note)
        combo = self.guide_align_combo
        previous = combo.currentText()
        combo.clear()
        combo.addItems(list(targets))
        if previous in targets:
            combo.setCurrentText(previous)
        elif targets:
            combo.setCurrentIndex(0)
        for widget in (combo, self.guide_horizontal_button, self.guide_vertical_button):
            widget.setEnabled(bool(targets))

    def _sync_guide_controls(self):
        options = self.owner.state.guides
        available = {(item["grain"], item["family"]) for item in self.owner.plot.guide_item.catalog()}
        for grain, checks in enumerate(self.guide_checks):
            for family, check in checks.items():
                with QtCore.QSignalBlocker(check):
                    check.setChecked(family in options["families"][grain])
                valid = (grain, family) in available
                check.setEnabled(valid)
                check.graphicsEffect().setEnabled(not valid)
                check.setToolTip("" if valid else "No member contains this grain's view axis.")
        with QtCore.QSignalBlocker(self.guide_check):
            self.guide_check.setChecked(options["enabled"])
        with QtCore.QSignalBlocker(self.guide_label_combo):
            self.guide_label_combo.setCurrentIndex(self.guide_label_combo.findData(options["label"]))
        self._sync_alignment_targets()

    def _create_appearance_panel(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        colors = QtWidgets.QFormLayout()
        self.grain_color_buttons = []
        for grain in (0, 1):
            button = QtWidgets.QPushButton()
            button.setToolTip(f"Choose the color for G{grain + 1} atoms, outlines and reference axes.")
            button.clicked.connect(lambda _checked=False, g=grain: self.owner._choose_grain_color(g))
            colors.addRow(f"G{grain + 1} color", button)
            self.grain_color_buttons.append(button)
        layout.addLayout(colors)
        label = QtWidgets.QLabel("Layer symbols and sizes · shared by G1 and G2")
        label.setWordWrap(True)
        layout.addWidget(label)
        self.appearance_symbols_scroll = QtWidgets.QScrollArea()
        self.appearance_symbols_scroll.setWidgetResizable(True)
        self.appearance_symbols_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.appearance_symbols_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        rows = QtWidgets.QWidget()
        self.appearance_symbols_layout = QtWidgets.QFormLayout(rows)
        # Font metrics vary by platform. Stack long rows instead of letting
        # their combined minimum widths overflow the vertical-only viewport.
        self.appearance_symbols_layout.setRowWrapPolicy(
            QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows
        )
        self.appearance_symbols_layout.setContentsMargins(0, 0, 4, 0)
        self.appearance_symbols_scroll.setWidget(rows)
        layout.addWidget(self.appearance_symbols_scroll)
        help_text = QtWidgets.QLabel(
            "Each layer needs a different symbol. Symbols already assigned to other layers are unavailable. "
            "Size 100% keeps the default; sizes still adjust with zoom."
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.appearance_reset_button = QtWidgets.QPushButton("Reset appearance")
        self.appearance_reset_button.setToolTip("Restore the original grain colors, default layer symbols and 100% sizes.")
        self.appearance_reset_button.clicked.connect(self.owner._reset_appearance)
        layout.addWidget(self.appearance_reset_button)
        self._rebuild_appearance_symbols()
        return panel

    @staticmethod
    def _symbol_label(symbol):
        names = {
            "o": "Circle", "d": "Diamond", "t": "Triangle 1", "s": "Square",
            "p": "Pentagon", "h": "Hexagon", "star": "Star", "+": "Plus",
            "x": "Cross", "t1": "Triangle 2", "t2": "Triangle 3", "t3": "Triangle 4",
        }
        return names.get(symbol, "Circle " + symbol.removeprefix("number:"))

    def _rebuild_appearance_symbols(self):
        state = self.owner.state
        while self.appearance_symbols_layout.rowCount():
            self.appearance_symbols_layout.removeRow(0)
        palette = list(dict.fromkeys(available_layer_symbols(state.layer_count) + state.layer_symbols))
        icons = {symbol: marker_icon(symbol, "#334155", filled=False, size=22) for symbol in palette}
        self.layer_symbol_combos = []
        self.layer_size_spins = []
        for layer in range(state.layer_count):
            combo = QtWidgets.QComboBox()
            combo.setIconSize(QtCore.QSize(22, 22))
            combo.setMinimumContentsLength(10)
            combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            for symbol in palette:
                combo.addItem(icons[symbol], self._symbol_label(symbol), symbol)
            combo.setCurrentIndex(combo.findData(state.layer_symbols[layer]))
            combo.currentIndexChanged.connect(
                lambda index, layer_index=layer: self.owner._on_layer_symbol_changed(layer_index, index)
            )
            self.appearance_symbols_layout.addRow(f"Layer {layer_name(layer)}", combo)
            self.layer_symbol_combos.append(combo)
            size_spin = QtWidgets.QDoubleSpinBox()
            size_spin.setRange(100 * MIN_LAYER_SIZE_SCALE, 100 * MAX_LAYER_SIZE_SCALE)
            size_spin.setDecimals(1)
            size_spin.setSingleStep(10)
            size_spin.setSuffix(" %")
            size_spin.setKeyboardTracking(False)
            size_spin.setValue(100 * state.layer_size_scales[layer])
            size_spin.setToolTip(
                f"Size of layer {layer_name(layer)} symbols in both grains, relative to the default."
            )
            size_spin.valueChanged.connect(
                lambda percentage, layer_index=layer: self.owner._on_layer_size_changed(layer_index, percentage)
            )
            # Keep the size on its own row so the symbols remain readable
            # in narrow docks and with wider fallback font metrics.
            self.appearance_symbols_layout.addRow("Size", size_spin)
            self.layer_size_spins.append(size_spin)
        self.appearance_symbols_layout.activate()
        self.appearance_symbols_scroll.setFixedHeight(min(180, self.appearance_symbols_layout.sizeHint().height() + 2))
        self._refresh_appearance_controls()
        if hasattr(self, "view_performance_tabs"):
            self.view_performance_tabs.updateGeometry()

    def _refresh_appearance_controls(self):
        state = self.owner.state
        for grain, button in enumerate(self.grain_color_buttons):
            color = state.grain_colors[grain]
            swatch = QtGui.QPixmap(18, 18)
            swatch.fill(QtGui.QColor(color))
            button.setIcon(QtGui.QIcon(swatch))
            button.setText(color)
        used = set(state.layer_symbols)
        for layer, combo in enumerate(self.layer_symbol_combos):
            symbol = state.layer_symbols[layer]
            with QtCore.QSignalBlocker(combo):
                combo.setCurrentIndex(combo.findData(symbol))
                for index in range(combo.count()):
                    key = combo.itemData(index)
                    available = key == symbol or key not in used
                    combo.model().item(index).setEnabled(available)
                    combo.setItemData(index, None if available else "Assigned to another layer", QtCore.Qt.ItemDataRole.ToolTipRole)
        for layer, spin in enumerate(self.layer_size_spins):
            with QtCore.QSignalBlocker(spin):
                spin.setValue(100 * state.layer_size_scales[layer])
        for grain, checks in enumerate(self.grain_layer_checks):
            for layer, check in enumerate(checks):
                check.setIcon(layer_marker_icon(grain, layer, color=state.grain_colors[grain], symbol=state.layer_symbols[layer]))
        for index, check in enumerate(self.region_checks):
            check.setStyleSheet(f"QCheckBox {{ color: {state.grain_colors[index // 2]}; font-weight: 600; }}")

    def _rebuild_layer_checks(self) -> None:
        if not hasattr(self, "axial_layer_checks_layout"):
            return
        for check in getattr(self, "layer_checks", []):
            check.deleteLater()
        while self.axial_layer_checks_layout.count():
            item = self.axial_layer_checks_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.grain_layer_checks = [[], []]
        self.layer_checks = []
        state = self.owner.state
        for layer in range(state.layer_count):
            for grain in (0, 1):
                geometry = state.geometries[grain]
                if layer >= geometry.layer_count:
                    continue  # Another phase may have more layers than this grain.
                spacing = state.crystal.scales[grain] * geometry.layer_spacing
                check = QtWidgets.QCheckBox(f"G{grain + 1} {layer_name(layer)}")
                check.setIcon(layer_marker_icon(
                    grain, layer, color=self.owner.state.grain_colors[grain],
                    symbol=self.owner.state.layer_symbols[layer],
                ))
                check.setIconSize(QtCore.QSize(18, 18))
                check.setToolTip(
                    f"Show G{grain + 1} layer {layer_name(layer)} atoms · "
                    f"z/a₀ = {layer*spacing:.6g}"
                )
                check.setChecked(layer in self.owner.state.visible_grain_layers[grain])
                check.toggled.connect(
                    lambda checked, grain_index=grain, layer_index=layer: (
                        self.owner._on_grain_layer_toggled(
                            grain_index, layer_index, checked
                        )
                    )
                )
                self.axial_layer_checks_layout.addWidget(check, layer, grain)
                self.grain_layer_checks[grain].append(check)

            compatibility_check = QtWidgets.QCheckBox(self.owner)
            compatibility_check.hide()
            compatibility_check.setChecked(layer in self.owner.state.visible_layers)
            compatibility_check.toggled.connect(
                lambda checked, index=layer: self.owner._on_axial_layer_toggled(
                    index, checked
                )
            )
            self.layer_checks.append(compatibility_check)

        self.axial_layer_checks_layout.setColumnStretch(0, 1)
        self.axial_layer_checks_layout.setColumnStretch(1, 1)
        self.axial_layer_checks_layout.activate()
        content_height = self.axial_layer_checks_layout.sizeHint().height()
        scroll_height = min(150, max(34, content_height + 2))
        self.axial_layer_scroll.setFixedHeight(scroll_height)
        if hasattr(self, "orientation_layers_tabs"):
            self.orientation_layers_tabs.updateGeometry()
        if hasattr(self, "appearance_symbols_layout"):
            self._rebuild_appearance_symbols()


def create_application() -> QtWidgets.QApplication:
    pg.setConfigOptions(antialias=True, foreground="#334155")
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    application.setApplicationName("Tilt GB Dichromatic Pattern")
    application.setStyle("Fusion")
    assets = Path(__file__).with_name("resources") / "icons"
    stylesheet = APPLICATION_STYLESHEET.replace(
        "__CHEVRON_DOWN__", (assets / "chevron-down.svg").as_posix()
    ).replace("__CHEVRON_UP__", (assets / "chevron-up.svg").as_posix())
    application.setStyleSheet(stylesheet)
    return application
