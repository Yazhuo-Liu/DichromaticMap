"""JSON boundary between the browser UI and DichromaticMap's Qt-free core.

This module is loaded into Pyodide. All physical calculations call the same
Python functions used by the desktop viewer.
"""

import base64
from dataclasses import asdict
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from dichromatic_map.appearance import default_layer_symbols
from dichromatic_map.boundary import boundary_options, index_boundary
from dichromatic_map.recurrence import recurrence, recurrence_csv
from dichromatic_map.symmetry_cells import symmetry_cells
from dichromatic_map.registry import registry, registry_csv
from dichromatic_map.primary import primary, primary_csv
from dichromatic_map.secondary import secondary, secondary_csv
from dichromatic_map.cells import StrainedCell, checked_integer_array, count_cell_atoms
from dichromatic_map.completion import cell_completion_candidates
from dichromatic_map.crystal import (
    CSLPreset, angle_presets, bicrystal,
    format_direction_components, in_plane_reference_axes, in_plane_reference_directions,
    matching_angle_preset, misorientation_range, projected_columns,
)
from dichromatic_map.guides import crystal_guides
from dichromatic_map.vectors import measure_vector, vector_readout_lines
from dichromatic_map.matching import (
    exact_csl_cell, local_near_pairs, projected_coincidence_sites, projected_near_pairs,
    same_layer_coincidence_sites,
)
from dichromatic_map.session import (
    FORMAT, SCHEMA_VERSION, _snapshot_from_payload, _state_payload, load_session,
)
from dichromatic_map.state import (
    CellVertex, PatternParameters, PatternState, SelectedAtom, default_crystal_angle_deg,
)
from dichromatic_map.strain import (
    SelectedCellStrain, selected_cell_strain_readout, strain_selected_cell,
)
from dichromatic_map.exports import build_export_tables
from dichromatic_map.displacements import normalize_grain_displacements


def _array(value):
    return np.asarray(value, dtype=float)


_MAX_SAFE_INTEGER = 2**53 - 1


def _safe_integer_values(values):
    """Check integer identities before a JSON number or Float64 buffer cast."""
    array = np.asarray(values)
    if not array.size:
        return
    if array.dtype.kind in "iuf":
        outside = array.max() > _MAX_SAFE_INTEGER or array.min() < -_MAX_SAFE_INTEGER
    else:
        outside = any(abs(int(value)) > _MAX_SAFE_INTEGER for value in array.flat)
    if outside:
        raise ValueError("Result exceeds the browser's safe integer range; use the Python or desktop interface")


def _safe_json_integers(value):
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        _safe_integer_values(value)
    elif isinstance(value, dict):
        for item in value.values():
            _safe_json_integers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _safe_json_integers(item)


def _axial_repeat(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float))
            or not np.isfinite(value) or not -4 <= value <= 4 or value != int(value)):
        raise ValueError("Axial repeat must be an integer between -4 and 4")
    return int(value)


def _crystal(request):
    """Grain 2 inherits grain 1 unless lattice2/axis2/ratio are given (as in PatternParameters)."""
    return bicrystal(
        (request["lattice"], request.get("lattice2") or request["lattice"]),
        (request["axis"], request.get("axis2") or request["axis"]),
        request.get("ratio", 1.0),
    )


def _layer_request(value):
    """One shared layer, or one layer per grain, as sent by the browser."""
    if isinstance(value, list):
        return tuple(int(layer) for layer in value)
    return int(value)


def _cell(cell):
    if cell is None:
        return None
    atoms = cell.atoms
    for values in (cell.m1, cell.m2, atoms):
        _safe_integer_values(values)
    return {
        "m1": cell.m1.tolist(), "m2": cell.m2.tolist(),
        "f1": cell.f1.tolist(), "f2": cell.f2.tolist(),
        "cell": cell.cell.tolist(), "max_strain": cell.max_strain,
        "atoms": list(atoms), "label": cell.label(),
    }


def _from_cell(value, lattice, axis="110", scale=1.0):
    if value is None:
        return None
    crystal = bicrystal(lattice, axis, scale)
    for field in ("m1", "m2"):
        _safe_integer_values(value[field])
    return StrainedCell(
        checked_integer_array(value["m1"]), checked_integer_array(value["m2"]),
        _array(value["f1"]), _array(value["f2"]), _array(value["cell"]),
        float(value["max_strain"]), crystal.lattice, crystal.axis, crystal.scale,
    )


def _reference_labels(axis):
    return ["[" + " ".join(map(str, vector)) + "]"
            for vector in in_plane_reference_directions(axis)]


def _metadata(request):
    crystal = _crystal(request)
    geometry = crystal.geometries[0]
    bounds = misorientation_range(crystal.axis, crystal.lattice, scale=crystal.scale)
    return {
        "lattice": geometry.lattice, "axis": geometry.axis,
        # Grain 2 fields are null for a homophase bicrystal.
        "lattice2": None if crystal.homophase else crystal.lattices[1],
        "axis2": None if crystal.homophase else crystal.axes[1],
        "homophase": crystal.homophase, "scale": crystal.scale, "label": crystal.label,
        "axis_label": geometry.axis_label,
        "layers": crystal.layer_count,
        "grain_layers": list(crystal.layer_counts),
        "layer_spacing": geometry.layer_spacing,
        "axial_period": geometry.axial_period,
        "axial_repeat_half_indices": geometry.axial_repeat_half_indices.tolist(),
        "frame_axis": geometry.frame[:, 2].tolist(),
        "symbols": default_layer_symbols(crystal.layer_count),
        "reference_labels": _reference_labels(geometry.axis),
        "grains": [{
            "lattice": grain.lattice, "axis": grain.axis, "axis_label": grain.axis_label,
            "layers": grain.layer_count, "layer_spacing": scale * grain.layer_spacing,
            "axial_period": scale * grain.axial_period,
            "reference_labels": _reference_labels(grain.axis),
        } for grain, scale in zip(crystal.geometries, crystal.scales)],
        "max_angle": bounds.maximum_deg,
        "period": bounds.period_deg, "sign_equivalent": bounds.sign_equivalent,
        "default_angle": default_crystal_angle_deg(crystal),
        "angle_snap_tolerance": 0.006,
        "preset_kind": "CSL" if crystal.homophase else "orientation relationship",
        "presets": [{"name": p.name, "angle": p.angle_deg, "label": p.label}
                    for p in angle_presets(crystal)],
    }


def _render_data(request):
    crystal = _crystal(request)
    angle = float(request["angle"])
    # Rendering consumes an already chosen physical angle. Interactive inputs
    # snap before any request; imported sessions retain their exact saved angle.
    preset = matching_angle_preset(angle, tolerance_deg=1e-10, lattice=crystal)
    bounds = misorientation_range(crystal.axis, crystal.lattice, scale=crystal.scale)
    if not 0 <= angle <= bounds.maximum_deg:
        raise ValueError("Misorientation is outside the allowed range")
    width, height = float(request["width"]), float(request["height"])
    if not 0 < width <= 150 or not 0 < height <= 150:
        raise ValueError("View is outside the browser range")
    center = tuple(request.get("center", (0, 0)))
    f = _array(request.get("deformations", [np.eye(2), np.eye(2)]))
    t = _array(request.get("translations", [[0, 0], [0, 0]]))
    displacements = normalize_grain_displacements(request.get("grain_displacements"))
    halo = 2 * float(request.get("local_distance", 0.1)) if request.get("local_matching") else 0.0
    grains = [projected_columns(width + 2 * halo, height + 2 * halo, sign * angle / 2,
                                center=center, deformation=f[g], lattice=crystal.lattices[g],
                                axis=crystal.axes[g], translation=t[g],
                                displacements=displacements[g], scale=crystal.scales[g])
              for g, sign in enumerate((1, -1))]
    for grain in grains:
        _safe_integer_values(grain.half_indices)
    # Rows keep [x, y, G1 layer]; different grains add each match's G2 layer
    # in a parallel array, since their axial layers are unrelated.
    partners = local_partners = None
    if crystal.homophase:
        matches = same_layer_coincidence_sites(*grains, 1e-6)
    else:
        matches, by_layer = projected_coincidence_sites(*grains, 1e-6)
        partners = np.concatenate(by_layer).astype(float)
    local = None
    if request.get("local_matching"):
        distance = float(request.get("local_distance", 0.1))
        pairs = (local_near_pairs(*grains, distance) if crystal.homophase
                 else projected_near_pairs(*grains, distance))
        local = np.column_stack((pairs.first, pairs.second, pairs.layers))
        if not crystal.homophase:
            local_partners = pairs.second_layers.astype(float)
    coincidences = np.empty((sum(len(points) for points in matches), 3), dtype=float)
    start = 0
    for layer, points in enumerate(matches):
        stop = start + len(points)
        coincidences[start:stop, :2] = points
        coincidences[start:stop, 2] = layer
        start = stop
    metadata = {
        "angle": angle, "preset": preset.name if preset else None,
        "exact_cell": _cell(exact_csl_cell(angle, lattice=crystal.lattice, axis=crystal.axis,
                                           scale=crystal.scale))
                      if not any(displacements) and np.all(f == np.eye(2)) and np.all(t == 0) else None,
        "layers": crystal.layer_count,
        "guides": crystal_guides(crystal, angle, f),
        "reference_axes": [in_plane_reference_axes(sign * angle / 2, f[g]).tolist()
                           for g, sign in enumerate((1, -1))],
    }
    return (metadata, [np.column_stack((grain.positions, grain.layers, grain.half_indices))
                       for grain in grains], coincidences, local, partners, local_partners)


def _render(request):
    """Preserve the JSON adapter used by exports, smoke checks and clients."""
    metadata, grains, coincidences, local, partners, local_partners = _render_data(request)
    result = {
        **metadata, "grains": [grain.tolist() for grain in grains],
        "coincidences": [[float(x), float(y), int(layer)] for x, y, layer in coincidences],
        "local": None if local is None else
        [[float(x1), float(y1), float(x2), float(y2), int(layer)]
         for x1, y1, x2, y2, layer in local],
    }
    # G2 layers exist only for two different grains; homophase output is unchanged.
    for name, values in (("coincidence_partners", partners), ("local_partners", local_partners)):
        if values is not None:
            result[name] = [int(value) for value in values]
    return result


def web_render(serialized):
    """Provide contiguous buffers for Pyodide without boxing every atom."""
    metadata, grains, coincidences, local, partners, local_partners = _render_data(
        json.loads(serialized))
    result = {
        "metadata": json.dumps(metadata, allow_nan=False),
        "grains": [grain.ravel() for grain in grains],
        "coincidences": coincidences.ravel(),
        "local": None if local is None else local.ravel(),
    }
    for name, values in (("coincidence_partners", partners), ("local_partners", local_partners)):
        if values is not None:
            result[name] = values
    return result


def _boundary_options(request):
    return boundary_options(
        _crystal(request), float(request["angle"]), _array(request["deformations"]),
        request["mode"], grain=request.get("grain", 0), plane=request.get("plane", "0 0 1"),
        inclination=request.get("inclination", 0.0),
        family1=request.get("family1", "111"), family2=request.get("family2", "331"),
    )


def _index_boundary(request):
    return index_boundary(
        _crystal(request), float(request["angle"]), _array(request["deformations"]),
        _array(request["boundary"]), max_index=request.get("max_index", 12),
    )


def _recurrence(request):
    histories = normalize_grain_displacements(request.get("grain_displacements"))
    if any(move["bounds"] is not None for history in histories for move in history):
        raise ValueError("Undo regional moves before analyzing GB periodicity.")
    result = recurrence(
        _crystal(request), request["angle"], _array(request["deformations"]),
        request["boundary"], request.get("max_length", 150.), request.get("tolerance", .1),
    )
    result["csv"] = recurrence_csv(result)
    return result


def _symmetry_cells(request):
    return symmetry_cells(
        _crystal(request), request["angle"], _array(request["deformations"]),
        _array(request["boundary"]), request.get("reference"),
        translations=request.get("translations"), grain_displacements=request.get("grain_displacements"),
        cutoff=request.get("cutoff", .1),
    )


def _registry(request):
    result = registry(
        _crystal(request), request["angle"], _array(request["deformations"]), request["boundary"],
        translations=request.get("translations"), grain_displacements=request.get("grain_displacements"),
        start=request.get("start", 0.), length=request.get("length", 30.),
        width=request.get("width", 1.), cutoff=request.get("cutoff", .5),
        layer=request.get("layer"), mode=request.get("mode", "mutual"),
        reference=request.get("reference"),
    )
    result["csv"] = registry_csv(result)
    return result


def _primary(request):
    result = primary(
        _crystal(request), request["angle"], _array(request["deformations"]), request["boundary"],
        request.get("reference"), family=request.get("family", "111"), anchor=request.get("anchor", 0),
        translations=request.get("translations"), grain_displacements=request.get("grain_displacements"),
    )
    result["csv"] = primary_csv(result)
    return result


def _secondary(request):
    result = secondary(
        _crystal(request), request["angle"], _array(request["deformations"]), request["boundary"],
        request.get("reference"), anchor=request.get("anchor", 0), mode=request.get("mode", "relative"),
        phase0=request.get("phase0", 0.), max_length=request.get("max_length", 150.),
        grain_displacements=request.get("grain_displacements"),
    )
    result["csv"] = secondary_csv(result)
    return result


def _count(request):
    polygons = _array(request["polygons"])
    crystal = _crystal(request)
    result = count_cell_atoms(
        polygons, float(request["angle"]), _array(request["deformations"]),
        crystal.lattice, crystal.axis,
        boundary_points=request.get("boundary") if request.get("use_boundary") else None,
        region_states=tuple(request.get("region_states", [True] * 4)),
        layer=_layer_request(request["layer"]), translations=_array(request["translations"]),
        grain_displacements=normalize_grain_displacements(request.get("grain_displacements")),
        scale=crystal.scale,
    )
    for values in (result.interior, result.boundary, result.half_open,
                   result.half_open_edges, result.half_open_corners):
        if values is not None:
            _safe_integer_values(values)
    return {
        "interior": result.interior.tolist(), "boundary": result.boundary.tolist(),
        "half_open": result.half_open.tolist() if result.half_open is not None else None,
        "half_open_edges": result.half_open_edges.tolist() if result.half_open_edges is not None else None,
        "half_open_corners": result.half_open_corners.tolist() if result.half_open_corners is not None else None,
        "areas": result.areas.tolist(),
        "half_open_available": result.half_open_available.tolist(),
    }


def _require_uniform_structure(request):
    if any(normalize_grain_displacements(request.get("grain_displacements"))) or request.get("custom_base", False):
        raise ValueError("Reset grain moves and any prior strained base before periodic uniform-strain analysis")


def _complete(request):
    _require_uniform_structure(request)
    crystal = _crystal(request)
    candidates = cell_completion_candidates(
        _array(request["polygons"]), float(request["angle"]),
        lattice=crystal.lattice, axis=crystal.axis,
        layer=_layer_request(request["layer"]), percent=float(request["percent"]),
        max_rotation_deg=float(request["rotation"]), scale=crystal.scale,
    )
    for candidate in candidates:
        _safe_integer_values(candidate.atoms)
    return [{"description": c.description, "source": c.source,
             "vertices": c.vertices.tolist(), "atoms": c.atoms,
             "areas": c.areas, "error": c.error,
             "strain": c.fit.cell.max_strain if c.fit else None}
            for c in candidates]


def _fit_selected(request):
    _require_uniform_structure(request)
    crystal = _crystal(request)
    fit = strain_selected_cell(
        _array(request["polygons"]), float(request["angle"]),
        percent=float(request["percent"]), lattice=crystal.lattice,
        axis=crystal.axis, layer=_layer_request(request["layer"]),
        max_rotation_deg=float(request["rotation"]), scale=crystal.scale,
    )
    return {"cell": _cell(fit.cell), "translations": fit.translations.tolist(),
            "vertices": fit.vertices.tolist(), "origin": fit.origin.tolist(),
            "residual": fit.residual, "rotations_deg": fit.rotations_deg.tolist(),
            "stretches": fit.stretches.tolist(),
            "readout": selected_cell_strain_readout(
                fit, float(request["angle"]),
                strain_limit_percent=float(request["percent"]),
                rotation_limit_deg=float(request["rotation"]),
            )}


def _vector(request):
    a, b = request["atoms"]
    crystal = _crystal(request)
    axial_repeat = _axial_repeat(request["axial_repeat"])
    for atom in (a, b):
        _safe_integer_values(atom["half_indices"])
        if "layer" not in atom:
            # The readout names each endpoint's layer, as the session format does.
            raise ValueError("Selected atoms need a grain, layer, position and half-indices")
    first, second = (
        SelectedAtom(_array(atom["position"]), int(atom["grain"]), int(atom["layer"]),
                     checked_integer_array(atom["half_indices"]))
        for atom in (a, b)
    )
    measured = measure_vector(
        crystal, first, second, float(request["angle"]),
        [_array(deformation) for deformation in request["deformations"]],
        axial_repeat,
    )

    def representation(coordinates, unit):
        return {
            "current": coordinates.current.tolist(),
            "lattice": coordinates.lattice.tolist(),
            "current_formatted": format_direction_components(coordinates.current, unit),
            "lattice_formatted": format_direction_components(coordinates.lattice, unit=""),
        }

    vectors = {}
    for (grain, full), (_, planar) in zip(measured.full, measured.in_plane, strict=True):
        unit = "a₀" if grain == 0 or crystal.scale == 1.0 else "a₀(G2)"
        vectors[f"G{grain + 1}"] = {
            **representation(full, unit),
            "in_plane": representation(planar, unit),
            "strained": full.strained,
        }
    # The browser colors grain-tagged lines and appends the displayed x/y
    # components itself, since display rotation never reaches this bridge.
    return {"displacement": measured.displacement.tolist(),
            "length": measured.length, "in_plane_length": measured.in_plane_length,
            "split": measured.split, "cross_grain": measured.cross_grain,
            "vectors": vectors,
            "lines": [{"text": line.text, "grain": line.grain}
                      for line in vector_readout_lines(measured)]}


def _state_from_browser(raw):
    parameters = PatternParameters(
        angle_deg=float(raw["angle"]), lattice_constant=float(raw.get("a0", 3.52)),
        width=12, height=9, marker_size=32, view_scale=1,
        lattice=raw["lattice"], axis=raw["axis"],
        lattice2=raw.get("lattice2"), axis2=raw.get("axis2"),
        lattice_ratio=float(raw.get("ratio", 1.0)),
    )
    state = PatternState(parameters)
    second_layer = (lambda vertex: None if state.crystal.homophase
                    else int(vertex.get("layer2", vertex["layer"])))
    state.angle_deg = float(raw["angle"])
    state.interaction_mode = raw.get("mode", "idle")
    state.display_rotation_deg = float(raw.get("display_rotation", 0))
    state.show_reference_axes = bool(raw.get("reference_axes", True))
    state.guides = raw.get("guides", state.guides)
    state.gb_max_index = raw.get("gb_max_index", state.gb_max_index)
    state.gb_max_length = raw.get("gb_max_length", state.gb_max_length)
    state.gb_tolerance = raw.get("gb_tolerance", state.gb_tolerance)
    state.grain_colors = list(raw["colors"])
    state.layer_symbols = list(raw["symbols"])
    state.layer_size_scales = list(raw["sizes"])
    state.selected_layer = int(raw.get("selected_layer", -1))
    state.visible_grain_layers = [set(layers) for layers in raw["visible_layers"]]
    state.selected_points = [_array(point) for point in raw["boundary"]]
    for atom in raw["atoms"]:
        _safe_integer_values(atom["half_indices"])
    state.selected_atoms = [SelectedAtom(_array(atom["position"]), int(atom["grain"]),
                                      int(atom["layer"]), checked_integer_array(atom["half_indices"]))
                            for atom in raw["atoms"]]
    state.manual_vertices = [CellVertex(_array(v["position"]), int(v["layer"]),
                                        v["source"], _array(v["endpoints"]), second_layer(v))
                             for v in raw["manual"]]
    state.manual_local_cutoff = raw.get("manual_local_cutoff")
    state.axial_repeat = _axial_repeat(raw.get("axial_repeat", 0))
    state.near_enabled = bool(raw.get("near_enabled", False))
    state.near_cell = _from_cell(raw.get("near_cell"), state.crystal)
    state.deformations = _array(raw["deformations"])
    state.translations = _array(raw["translations"])
    state.grain_displacements = normalize_grain_displacements(raw.get("grain_displacements"))
    if raw.get("manual_original") is not None:
        state.manual_unstrained_vertices = [
            CellVertex(_array(v["position"]), int(v["layer"]), v["source"],
                       _array(v["endpoints"]), second_layer(v)) for v in raw["manual_original"]
        ]
        state.manual_unstrained_cutoff = raw.get("manual_unstrained_cutoff", state.manual_local_cutoff)
    if raw.get("manual_fit") is not None:
        fit = raw["manual_fit"]
        state.manual_strain_fit = SelectedCellStrain(
            _from_cell(fit["cell"], state.crystal),
            _array(fit["translations"]), _array(fit["vertices"]),
            _array(fit["origin"]), float(fit["residual"]),
            _array(fit["rotations_deg"]), _array(fit["stretches"]),
        )
    return state


def _save_session(request):
    state = _state_from_browser(request["state"])
    settings = request["settings"]
    view = request["view_range"]
    payload = {"format": FORMAT, "schema_version": SCHEMA_VERSION,
               "state": _state_payload(state), "settings": settings, "view_range": view}
    _snapshot_from_payload(payload)
    members = {"session.json": json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                           indent=2).encode("utf-8")}
    members.update({name: text.encode("utf-8")
                    for name, text in build_export_tables(state, settings).items()})
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _load_session(request):
    encoded = base64.b64decode(request["bytes"], validate=True)
    path = "/tmp/browser-import.dmap"
    with open(path, "wb") as stream:
        stream.write(encoded)
    snapshot = load_session(path)
    return {"state": _state_payload(snapshot.state), "settings": snapshot.settings,
            "view_range": snapshot.view_range}


_ACTIONS = {
    "metadata": _metadata, "render": _render,
    "boundary_options": _boundary_options, "index_boundary": _index_boundary,
    "recurrence": _recurrence, "symmetry_cells": _symmetry_cells,
    "registry": _registry,
    "primary": _primary,
    "secondary": _secondary,
    "count": _count, "complete": _complete, "fit_selected": _fit_selected,
    "vector": _vector, "save_session": _save_session, "load_session": _load_session,
}


def web_dispatch(serialized):
    request = json.loads(serialized)
    action = request.pop("action")
    if action not in _ACTIONS:
        raise ValueError("Unknown browser action")
    result = _ACTIONS[action](request)
    _safe_json_integers(result)
    return json.dumps(result, allow_nan=False)
