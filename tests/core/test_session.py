"""Real session archives, physical roundtrips and invalid-data isolation."""

import json
import struct
import zipfile

import numpy as np
import pytest

from dichromatic_map import crystal, session
from dichromatic_map.appearance import DEFAULT_GRAIN_COLORS, default_layer_symbols
from dichromatic_map.state import CellVertex, PatternParameters, PatternState, SelectedAtom
from dichromatic_map.strain import strain_selected_cell
from .helpers import fcc22_diamond_pairs

SETTINGS = dict(region_states=(True, False, False, True), manual_visible=True,
                show_common_cell=False, local_distance=0.05,
                manual_strain_percent=2.0, manual_rotation_deg=1.0)
VIEW = (-7.125, 9.875, -8.25, 5.75)


def populated_state():
    state = PatternState(PatternParameters(lattice="SC", axis="111", angle_deg=17.123456789,
                                           width=14, height=8, lattice_constant=4.1,
                                           marker_size=25, view_scale=1.5))
    state.gb_max_index = 9
    state.gb_max_length = 95.5
    state.gb_tolerance = 0.025
    state.display_rotation_deg = 33.7
    state.show_reference_axes = False
    state.grain_colors = ["#116633", "#9922aa"]
    state.layer_symbols = ["number:256", "star", "t2"]
    state.layer_size_scales = [0.25, 1.75, 4.0]
    state.selected_layer = 1
    state.visible_grain_layers = [{0, 2}, {1, 2}]
    state.visible_layers = {2}
    state.selected_points = [np.array([-1.2, 0.5]), np.array([3.7, 5.2])]
    state.deformations = (np.array([[1.01, 0.02], [0., 0.99]]), np.array([[1., 0.], [-0.01, 1.03]]))
    state.translations = np.array([[0.12, 0.25], [-0.4, 0.3]])
    state.axial_repeat = -3
    for grain, sign in enumerate((1, -1)):
        points = crystal.projected_columns(8, 8, sign * state.angle_deg / 2,
                                           lattice="SC", axis="111",
                                           deformation=state.deformations[grain],
                                           translation=state.translations[grain])
        index = np.flatnonzero(points.layers == 1)[3]
        state.selected_atoms.append(SelectedAtom(points.positions[index], grain, 1,
                                                 points.half_indices[index]))
    state.manual_vertices = [CellVertex(np.array([0.5, 0.75]), 1, "local",
                                       np.array([[0.49, 0.76], [0.51, 0.74]]))]
    state.manual_local_cutoff = 0.05
    state.near_enabled = True
    state.interaction_mode = "cell"
    return state


def manual_strain_state():
    state = PatternState(PatternParameters(angle_deg=22))
    _, polygons = fcc22_diamond_pairs()
    # Shift the original cell to exercise nonzero post-deformation translations.
    from dichromatic_map.cells import bases
    for grain, basis in enumerate(bases(22)):
        polygons[grain] += basis @ [3, 1]
    original = [CellVertex(pair.mean(axis=0), 1, "local", pair.copy())
                for pair in polygons.transpose(1, 0, 2)]
    fit = strain_selected_cell(polygons, 22, layer=1)
    state.manual_unstrained_vertices = original
    state.manual_unstrained_cutoff = state.manual_local_cutoff = 0.05
    state.manual_strain_fit = fit
    state.near_enabled = True
    state.near_cell = fit.cell
    state.deformations = (fit.cell.f1, fit.cell.f2)
    state.translations = fit.translations.copy()
    state.manual_vertices = [CellVertex(pair.mean(axis=0), 1, "CSL", pair.copy())
                             for pair in fit.vertices.transpose(1, 0, 2)]
    return state


def add_legacy_settings(payload, method="local"):
    payload["state"].pop("guides")
    payload["state"].pop("gb_max_index")
    payload["state"].pop("gb_max_length")
    payload["state"].pop("gb_tolerance")
    payload["settings"].update(strain_percent=2.0, search_index=12)
    payload["state"]["near_method"] = method


@pytest.mark.parametrize("applied", [False, True])
def test_legacy_search_import_preserves_geometry_without_enabling_matching(tmp_path, applied):
    path = tmp_path / "legacy.dmap"
    state = PatternState(PatternParameters(angle_deg=22))
    state.near_enabled = True
    session.save_session(path, state, SETTINGS, VIEW)
    # Archived first candidate from v0.2.2, FCC [110], 22 degrees.
    cell = dict(
        m1=[[-7, -7], [3, -8]], m2=[[-8, -2], [1, -9]],
        f1=[[0.9883002959912133, -0.009548121625222302], [-0.009548121625222302, 0.9914614164105366]],
        f2=[[1.0081291150644132, 0.009176107957433417], [0.009176107957433417, 1.0113536588026588]],
        cell=[[5.386790129279737, 3.2093480234670486], [-2.0352024901766974, 8.690538306837933]],
        max_strain=0.019797201308067836, lattice="FCC", axis="110", scale=1.0,
    )

    def downgrade(payload):
        payload["schema_version"] = 6
        add_legacy_settings(payload, "strain")
        if applied:
            payload["state"].update(near_cell=cell, deformations=[cell["f1"], cell["f2"]])

    rewrite_metadata(path, downgrade)
    snapshot = session.load_session(path)
    assert snapshot.settings == SETTINGS
    session.save_session(path, snapshot.state, snapshot.settings, VIEW)
    after = session.load_session(path).state
    assert not after.near_enabled and after.manual_strain_fit is None
    if applied:
        np.testing.assert_array_equal(after.near_cell.cell, cell["cell"])
        np.testing.assert_array_equal(after.deformations, [cell["f1"], cell["f2"]])
    else:
        assert after.near_cell is None
        np.testing.assert_array_equal(after.deformations, [np.eye(2)] * 2)


@pytest.mark.parametrize("field, invalid", [
    ("near_method", "invalid"), ("search_index", 0), ("strain_percent", 1e3),
])
def test_legacy_method_and_limits_checked_before_migration(tmp_path, field, invalid):
    path = tmp_path / "legacy.dmap"
    session.save_session(path, populated_state(), SETTINGS, VIEW)

    def downgrade(payload):
        payload["schema_version"] = 6
        add_legacy_settings(payload)
        section = "state" if field == "near_method" else "settings"
        payload[section][field] = invalid

    rewrite_metadata(path, downgrade)
    with pytest.raises(ValueError):
        session.load_session(path)


def drop_schema_6_fields(payload):
    """Remove grain-2 parameters and vertex layers, as in a schema 5 file."""
    add_legacy_settings(payload)
    state = payload["state"]
    for field in ("lattice2", "axis2", "lattice_ratio"):
        state["parameters"].pop(field)
    for vertices in (state["manual_vertices"], state["manual_unstrained_vertices"] or []):
        for vertex in vertices:
            vertex.pop("second_layer")
    for cell in (state["near_cell"], (state["manual_strain_fit"] or {}).get("cell")):
        if cell is not None:
            cell.pop("scale")


def rewrite_metadata(path, mutate):
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    payload = json.loads(members["session.json"])
    mutate(payload)
    members["session.json"] = json.dumps(payload).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def test_roundtrip_full_state_and_partial_picking_without_cached_results(tmp_path):
    path = tmp_path / "with spaces.dmap"
    before = populated_state()
    session.save_session(path, before, SETTINGS, VIEW)
    snapshot = session.load_session(path)
    after = snapshot.state
    assert after is not before
    assert after.parameters == before.parameters
    assert after.angle_deg == 17.123456789
    assert after.display_rotation_deg == 33.7
    assert after.gb_max_index == 9
    assert after.gb_max_length == 95.5 and after.gb_tolerance == 0.025
    assert not after.show_reference_axes
    assert after.grain_colors == before.grain_colors == ["#116633", "#9922aa"]
    assert after.layer_symbols == before.layer_symbols == ["number:256", "star", "t2"]
    assert after.layer_size_scales == before.layer_size_scales == [0.25, 1.75, 4.0]
    assert after.selected_layer == 1
    assert after.visible_grain_layers == [{0, 2}, {1, 2}]
    assert after.visible_layers == {2}
    assert after.axial_repeat == -3
    assert after.near_enabled
    assert after.manual_local_cutoff == 0.05
    assert after.interaction_mode == "cell"
    assert after.grains == [] and after.manual_counts is None and after.buffer_bounds is None
    assert snapshot.settings == SETTINGS
    assert snapshot.view_range == VIEW
    for name in ("selected_points", "deformations", "translations"):
        np.testing.assert_array_equal(getattr(after, name), getattr(before, name))
    for actual, expected in zip(after.selected_atoms, before.selected_atoms):
        assert actual.grain_index == expected.grain_index and actual.layer == expected.layer
        np.testing.assert_array_equal(actual.position, expected.position)
        np.testing.assert_array_equal(actual.half_indices, expected.half_indices)
    assert len(after.manual_vertices) == 1
    np.testing.assert_array_equal(after.manual_vertices[0].grain_positions,
                                  before.manual_vertices[0].grain_positions)
    after.translations[0, 0] = 99
    assert before.translations[0, 0] == 0.12
    after.layer_size_scales[1] = 2.0
    assert before.layer_size_scales[1] == 1.75
    with zipfile.ZipFile(path) as archive:
        assert set(archive.namelist()) == {"session.json", "counts.csv", "vectors.csv", "strain.csv", "README.txt"}
        data = archive.read("session.json").decode()
        assert json.loads(data)["schema_version"] == session.SCHEMA_VERSION
        assert "grain_signature" not in data and "worker" not in data and "buffer_bounds" not in data
        assert archive.read("vectors.csv").decode().strip()


def test_roundtrip_applied_manual_strain_keeps_restore_original_data(tmp_path):
    state = manual_strain_state()
    path = tmp_path / "strained.dmap"
    session.save_session(path, state, SETTINGS, VIEW)
    after = session.load_session(path).state
    assert after.manual_strain_fit is not None
    np.testing.assert_array_equal(after.near_cell.cell, state.near_cell.cell)
    assert after.manual_unstrained_cutoff == 0.05
    for name in ("translations", "vertices", "origin", "rotations_deg", "stretches"):
        np.testing.assert_array_equal(getattr(after.manual_strain_fit, name),
                                      getattr(state.manual_strain_fit, name))
    for actual, expected in zip(after.manual_unstrained_vertices, state.manual_unstrained_vertices):
        np.testing.assert_array_equal(actual.grain_positions, expected.grain_positions)
        assert actual.source == "local" and actual.layer == 1
    assert all(vertex.source == "CSL" for vertex in after.manual_vertices)
    # Re-applying the preserved original pairs produces the same strain and shifts.
    polygons = np.stack([vertex.grain_positions for vertex in after.manual_unstrained_vertices], axis=1)
    repeated = strain_selected_cell(polygons, after.angle_deg, layer=1)
    np.testing.assert_allclose(repeated.translations, after.translations, atol=1e-12)
    np.testing.assert_allclose([repeated.cell.f1, repeated.cell.f2], after.deformations, atol=1e-12)


def test_manual_displacement_history_and_moved_atom_roundtrip(tmp_path):
    from dichromatic_map.displacements import apply_displacements

    before = populated_state()
    first = before.selected_atoms[0]
    x, y = first.position
    before.grain_displacements = [[
        {"delta": [0.25, -0.75], "bounds": [x - .1, x + .1, y - .1, y + .1]},
        {"delta": [3.5, 2.25], "bounds": None},
    ], []]
    moved = apply_displacements(first.position[None], before.grain_displacements[0])[0]
    before.selected_atoms[0] = SelectedAtom(moved, 0, first.layer, first.half_indices)
    before.interaction_mode = "translate"  # unfinished rectangle selection is transient
    path = tmp_path / "displaced.dmap"
    session.save_session(path, before, SETTINGS, VIEW)
    after = session.load_session(path).state
    assert after.grain_displacements == before.grain_displacements
    assert after.interaction_mode == "idle"
    np.testing.assert_allclose(after.selected_atoms[0].position, first.position + [3.75, 1.5])
    np.testing.assert_array_equal(after.selected_atoms[0].half_indices, first.half_indices)
    after.grain_displacements[0][0]["delta"][0] = 99
    assert before.grain_displacements[0][0]["delta"][0] == .25
    # The selected atom's coordinates are verified against the entire history.
    rewrite_metadata(path, lambda payload: payload["state"]["selected_atoms"][0].update(
        position=first.position.tolist()))
    with pytest.raises(ValueError, match="atom position"):
        session.load_session(path)


@pytest.mark.parametrize("histories", [
    [], [[], [], []], [[{"delta": [True, 0], "bounds": None}], []],
    [[{"delta": ["1", 0], "bounds": None}], []],
    [[{"delta": [1, 0], "bounds": [1, -1, 0, 2]}], []],
    [[{"delta": [1, 0], "bounds": [0, 1, 0, 0]}], []],
    [[{"delta": [float("inf"), 0], "bounds": None}], []],
    [[{"delta": [1, 0], "bounds": None, "ignored": True}], []],
    [[{"delta": [1, 0], "bounds": None}] * 65, []],
])
def test_invalid_displacement_history_rejected(tmp_path, histories):
    path = tmp_path / "bad-displacement.dmap"
    session.save_session(path, PatternState(PatternParameters()), SETTINGS, VIEW)
    rewrite_metadata(path, lambda payload: payload["state"].update(grain_displacements=histories))
    with pytest.raises(ValueError):
        session.load_session(path)


def test_displacements_cannot_retain_stale_applied_cell_metadata(tmp_path):
    state = manual_strain_state()
    state.grain_displacements = [[{"delta": [0, 0], "bounds": None}], []]
    with pytest.raises(ValueError, match="clearing the applied common-cell"):
        session.save_session(tmp_path / "stale.dmap", state, SETTINGS, VIEW)


def test_save_uses_current_geometry_and_exact_angle_not_launch_parameters(tmp_path):
    state = PatternState(PatternParameters())
    state.apply_crystal(crystal.bicrystal("BCC", "100"))
    state.angle_deg = 2 * np.degrees(np.arctan(1 / 3))
    state.visible_grain_layers = [set(range(state.geometry.layer_count)) for _ in range(2)]
    path = tmp_path / "changed.dmap"
    session.save_session(path, state, SETTINGS, VIEW)
    after = session.load_session(path).state
    assert (after.parameters.lattice, after.parameters.axis) == ("BCC", "100")
    assert after.angle_deg == state.angle_deg
    assert state.parameters.lattice == "FCC"  # Saving did not mutate launch parameters.


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(format="another-format"),
    lambda p: p.update(schema_version=999),
    lambda p: p.update(schema_version=True),
    lambda p: p["state"].update(gb_max_index=True),
    lambda p: p["state"].update(gb_max_index=49),
    lambda p: p["state"].update(gb_max_length=0.99),
    lambda p: p["state"].update(gb_tolerance=0.51),
    lambda p: p.update(view_range=[1, -1, 0, 2]),
    lambda p: p["state"]["parameters"].update(angle_deg=float("nan")),
    lambda p: p["state"]["parameters"].update(width=float("inf")),
    lambda p: p["state"]["parameters"].update(angle_deg=61),
    lambda p: p["state"]["parameters"].update(axis="0 0 0"),
    lambda p: p["state"].update(deformations=[[[1, 0], [0, -1]], [[1, 0], [0, 1]]]),
    lambda p: p["state"].update(translations=[[0, 0, 0], [0, 0, 0]]),
    lambda p: p["state"].update(translations=[[True, 0], [0, 0]]),
    lambda p: p["state"].update(selected_layer=99),
    lambda p: p["state"].update(visible_grain_layers=[[0, 0], [1]]),
    lambda p: p["state"].update(axial_repeat=5),
    lambda p: p["state"].update(show_reference_axes=1),
    lambda p: p["state"].update(grain_colors=["red", "#123456"]),
    lambda p: p["state"].update(grain_colors=["#123456"]),
    lambda p: p["state"].update(grain_colors=["#12345678", "#123456"]),
    lambda p: p["state"].update(layer_symbols=["o", "o", "t"]),
    lambda p: p["state"].update(layer_symbols=["o", "d"]),
    lambda p: p["state"].update(layer_symbols=["o", "d", "number:257"]),
    lambda p: p["state"].update(layer_symbols=["o", "d", "unknown"]),
    lambda p: p["state"].pop("grain_colors"),
    lambda p: p["state"].pop("layer_size_scales"),
    lambda p: p["state"].update(layer_size_scales=[1, 1]),
    lambda p: p["state"].update(layer_size_scales=[1, True, 1]),
    lambda p: p["state"].update(layer_size_scales=[1, "2", 1]),
    lambda p: p["state"].update(layer_size_scales=[1, float("nan"), 1]),
    lambda p: p["state"].update(layer_size_scales=[1, float("inf"), 1]),
    lambda p: p["state"].update(layer_size_scales=[1, 0.24, 1]),
    lambda p: p["state"].update(layer_size_scales=[1, 4.01, 1]),
    lambda p: p["state"].update(near_method="unknown"),
    lambda p: p["state"].update(interaction_mode="unknown"),
    lambda p: p["state"]["manual_vertices"][0].update(grain_positions=None),
    lambda p: p["state"]["selected_atoms"][0].update(grain_index=3),
    lambda p: p["state"]["selected_atoms"][0].update(position=[0, 0]),
    lambda p: p["state"]["selected_atoms"][0].update(half_indices=[1, 0, 0]),
    lambda p: p["state"]["manual_vertices"][0].update(source="unknown"),
    lambda p: p["settings"].update(search_index=0),
    lambda p: p["settings"].update(region_states=[True, False]),
    lambda p: p["settings"].update(local_distance=-1),
    lambda p: p["settings"].update(unrecognized=True),
])
def test_invalid_metadata_is_rejected(tmp_path, mutate):
    path = tmp_path / "invalid.dmap"
    session.save_session(path, populated_state(), SETTINGS, VIEW)
    rewrite_metadata(path, mutate)
    with pytest.raises(ValueError):
        session.load_session(path)


@pytest.mark.parametrize("mutate", [
    lambda p: p["state"].update(manual_unstrained_vertices=None),
    lambda p: p["state"]["manual_strain_fit"].update(translations=[[0, 0], [0, 0]]),
    lambda p: p["state"]["manual_strain_fit"].update(stretches=[[1, 1], [1, 1]]),
    lambda p: p["state"]["near_cell"].update(cell=[[1, 0], [0, 1]]),
    lambda p: p["state"]["near_cell"].update(max_strain=0),
])
def test_inconsistent_applied_strain_is_rejected(tmp_path, mutate):
    path = tmp_path / "invalid-strain.dmap"
    session.save_session(path, manual_strain_state(), SETTINGS, VIEW)
    rewrite_metadata(path, mutate)
    with pytest.raises(ValueError):
        session.load_session(path)


def test_invalid_quad_is_rejected(tmp_path):
    path = tmp_path / "crossed.dmap"
    session.save_session(path, manual_strain_state(), SETTINGS, VIEW)
    def cross(payload):
        vertices = payload["state"]["manual_vertices"]
        vertices[1], vertices[2] = vertices[2], vertices[1]
    rewrite_metadata(path, cross)
    with pytest.raises(ValueError, match="convex"):
        session.load_session(path)


@pytest.mark.parametrize("content", [b"not a zip archive", b"PK\x03\x04truncated"])
def test_invalid_zip_is_rejected(tmp_path, content):
    path = tmp_path / "bad.dmap"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        session.load_session(path)


def test_oversized_or_unexpected_archive_members_are_rejected(tmp_path):
    path = tmp_path / "large.dmap"
    session.save_session(path, PatternState(PatternParameters()), SETTINGS, VIEW)
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("../../outside.txt", b"never extracted")
    with pytest.raises(ValueError, match="members"):
        session.load_session(path)
    session.save_session(path, PatternState(PatternParameters()), SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["counts.csv"] = b"0" * (session.MAX_MEMBER_BYTES + 1)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="too large"):
        session.load_session(path)


def test_duplicate_json_fields_are_rejected(tmp_path):
    path = tmp_path / "duplicate.dmap"
    session.save_session(path, PatternState(PatternParameters()), SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["session.json"] = b'{"schema_version":1,"schema_version":2}'
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="Duplicate"):
        session.load_session(path)


@pytest.mark.parametrize("failure", ["validation", "tables", "replace"])
def test_failed_save_preserves_existing_file_and_removes_temporary(tmp_path, monkeypatch, failure):
    path = tmp_path / "existing.dmap"
    path.write_bytes(b"existing user data")
    state = PatternState(PatternParameters())
    if failure == "validation":
        state.angle_deg = float("nan")
    elif failure == "tables":
        from dichromatic_map import exports
        def fail(*_args):
            raise ValueError("Unable to produce tables")
        monkeypatch.setattr(exports, "build_export_tables", fail)
    else:
        def fail(*_args):
            raise OSError("Cannot replace destination")
        monkeypatch.setattr(session.os, "replace", fail)
    with pytest.raises((ValueError, OSError)):
        session.save_session(path, state, SETTINGS, VIEW)
    assert path.read_bytes() == b"existing user data"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("version", [3, 4])
def test_legacy_schema_restores_existing_vertices_and_appearance(tmp_path, version):
    path = tmp_path / "version3.dmap"
    before = populated_state()
    session.save_session(path, before, SETTINGS, VIEW)
    def downgrade(payload):
        drop_schema_6_fields(payload)
        payload["schema_version"] = version
        payload["state"].pop("grain_displacements")
    rewrite_metadata(path, downgrade)
    after = session.load_session(path).state
    assert after.layer_size_scales == before.layer_size_scales
    assert after.grain_colors == before.grain_colors
    assert after.manual_vertices[0].source == "local"
    assert after.grain_displacements == [[], []]
    np.testing.assert_array_equal(after.manual_vertices[0].grain_positions,
                                  before.manual_vertices[0].grain_positions)


@pytest.mark.parametrize("count,source", [(2, "symmetry"), (3, "closure")])
def test_generated_vertex_provenance_roundtrip_requires_schema_4(tmp_path, count, source):
    from dichromatic_map.completion import cell_completion_candidates

    _, polygons = fcc22_diamond_pairs()
    candidate = cell_completion_candidates(polygons[:, :count], 22, layer=1)[0]
    state = PatternState(PatternParameters(angle_deg=22))
    state.near_enabled = True
    state.manual_vertices = [
        CellVertex(pair.mean(axis=0), 1, "local" if index < count else source, pair.copy())
        for index, pair in enumerate(candidate.vertices.transpose(1, 0, 2))
    ]
    state.manual_local_cutoff = 0.05
    path = tmp_path / "generated.dmap"
    session.save_session(path, state, SETTINGS, VIEW)
    after = session.load_session(path).state
    assert after.manual_vertices[-1].source == source
    np.testing.assert_array_equal(
        [v.grain_positions for v in after.manual_vertices],
        [v.grain_positions for v in state.manual_vertices],
    )
    def downgrade(payload):
        drop_schema_6_fields(payload)
        payload["schema_version"] = 3
        payload["state"].pop("grain_displacements")
    rewrite_metadata(path, downgrade)
    with pytest.raises(ValueError, match="vertex source"):
        session.load_session(path)


def test_corrupted_deflate_stream_is_rejected_as_invalid_session(tmp_path):
    path = tmp_path / "corrupted-stream.dmap"
    session.save_session(path, PatternState(PatternParameters()), SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        metadata = archive.getinfo("session.json")
        assert metadata.compress_type == zipfile.ZIP_DEFLATED
        offset = metadata.header_offset
    damaged = bytearray(path.read_bytes())
    # The local header contains filename/extra lengths at bytes 26 and 28.
    name_length, extra_length = struct.unpack_from("<HH", damaged, offset + 26)
    start = offset + 30 + name_length + extra_length
    damaged[start] = 0x07  # A final deflate block with reserved block type 3.
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="Invalid DichromaticMap session"):
        session.load_session(path)


@pytest.mark.parametrize("axis", ["111", "1 1 6"])
def test_schema_1_migrates_appearance_defaults_without_changing_physical_state(tmp_path, axis):
    before = PatternState(PatternParameters(lattice="SC", axis=axis, angle_deg=17.5))
    before.display_rotation_deg = 12.75
    before.grain_colors = ["#abcdef", "#112233"]
    before.layer_size_scales = [1.75] * before.geometry.layer_count
    path = tmp_path / "legacy.dmap"
    session.save_session(path, before, SETTINGS, VIEW)

    def downgrade(payload):
        drop_schema_6_fields(payload)
        payload["schema_version"] = 1
        payload["state"].pop("grain_colors")
        payload["state"].pop("layer_symbols")
        payload["state"].pop("layer_size_scales")
        payload["state"].pop("grain_displacements")

    rewrite_metadata(path, downgrade)
    after = session.load_session(path).state
    assert after.geometry.axis == before.geometry.axis
    assert after.angle_deg == 17.5 and after.display_rotation_deg == 12.75
    assert after.grain_colors == list(DEFAULT_GRAIN_COLORS)
    assert after.layer_symbols == default_layer_symbols(after.geometry.layer_count)
    assert len(set(after.layer_symbols)) == after.geometry.layer_count
    assert after.layer_size_scales == [1.0] * after.geometry.layer_count
    if axis == "1 1 6":
        assert after.geometry.layer_count == 38
    session.save_session(path, after, SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        assert json.loads(archive.read("session.json"))["schema_version"] == session.SCHEMA_VERSION


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_schema_does_not_accept_unversioned_appearance_fields(tmp_path, version):
    path = tmp_path / "wrong-version.dmap"
    session.save_session(path, populated_state(), SETTINGS, VIEW)
    rewrite_metadata(path, lambda payload: payload.update(schema_version=version))
    with pytest.raises(ValueError, match="state fields"):
        session.load_session(path)


def test_schema_2_retains_colors_symbols_and_physical_state_with_default_sizes(tmp_path):
    before = populated_state()
    path = tmp_path / "legacy-appearance.dmap"
    session.save_session(path, before, SETTINGS, VIEW)

    def downgrade(payload):
        drop_schema_6_fields(payload)
        payload["schema_version"] = 2
        payload["state"].pop("layer_size_scales")
        payload["state"].pop("grain_displacements")

    rewrite_metadata(path, downgrade)
    after = session.load_session(path).state
    assert after.grain_colors == before.grain_colors
    assert after.layer_symbols == before.layer_symbols
    assert after.layer_size_scales == [1.0] * after.geometry.layer_count
    assert after.parameters == before.parameters
    assert after.angle_deg == before.angle_deg
    assert after.display_rotation_deg == before.display_rotation_deg
    np.testing.assert_array_equal(after.deformations, before.deformations)
    np.testing.assert_array_equal(after.translations, before.translations)
    session.save_session(path, after, SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read("session.json"))
        assert metadata["schema_version"] == session.SCHEMA_VERSION
        assert metadata["state"]["layer_size_scales"] == [1.0] * after.geometry.layer_count


@pytest.mark.parametrize("field,value", [
    ("grain_colors", ["not-a-color", "#123456"]),
    ("layer_symbols", ["o", "o"]),
    ("layer_symbols", ["o"]),
    ("layer_symbols", ["o", "unknown"]),
    ("layer_size_scales", [1]),
    ("layer_size_scales", [True, 1]),
    ("layer_size_scales", [0.2, 1]),
    ("layer_size_scales", [1, 5]),
    ("layer_size_scales", [float("nan"), 1]),
])
def test_invalid_appearance_save_preserves_existing_destination(tmp_path, field, value):
    path = tmp_path / "existing.dmap"
    path.write_bytes(b"existing user data")
    state = PatternState(PatternParameters())
    setattr(state, field, value)
    with pytest.raises(ValueError):
        session.save_session(path, state, SETTINGS, VIEW)
    assert path.read_bytes() == b"existing user data"
    assert list(tmp_path.iterdir()) == [path]


def test_guides_roundtrip_without_physical_side_effects(tmp_path):
    path = tmp_path / "guides.dmap"
    state = manual_strain_state()
    session.save_session(path, state, SETTINGS, VIEW)
    with zipfile.ZipFile(path) as archive:
        tables = {n: archive.read(n) for n in archive.namelist() if n.endswith(".csv")}
    state.guides = dict(enabled=True, families=[["111"], ["110", "112"]],
                        label="direction", anchor=[-2.3, 5.4])
    state.interaction_mode = "guide"
    session.save_session(path, state, SETTINGS, VIEW)
    restored = session.load_session(path).state
    assert restored.interaction_mode == "idle"
    assert restored.guides == state.guides
    np.testing.assert_array_equal(restored.deformations, state.deformations)
    with zipfile.ZipFile(path) as archive:
        assert all(archive.read(n) == data for n, data in tables.items())


@pytest.mark.parametrize("updates", [
    dict(enabled=1), dict(families=[["100"]]), dict(families=[[], ["111", "111"]]),
    dict(families=[["113"], []]), dict(label="miller"), dict(anchor=[0, float("nan")]),
    dict(anchor=[1, False]), dict(anchor=[0, 0, 0]), dict(unknown=True),
])
def test_invalid_guide_settings_rejected(tmp_path, updates):
    path = tmp_path / "invalid-guides.dmap"
    session.save_session(path, populated_state(), SETTINGS, VIEW)
    rewrite_metadata(path, lambda p: p["state"]["guides"].update(updates))
    with pytest.raises(ValueError):
        session.load_session(path)

@pytest.mark.parametrize("has_guides", [False, True])
def test_v7_boundary_defaults_preserve_points(tmp_path, has_guides):
    path = tmp_path / "before-gb-indexing.dmap"
    before = populated_state()
    before.guides["enabled"] = True
    session.save_session(path, before, SETTINGS, VIEW)

    def downgrade(payload):
        payload["schema_version"] = 7
        payload["state"].pop("gb_max_index")
        payload["state"].pop("gb_max_length")
        payload["state"].pop("gb_tolerance")
        if not has_guides:
            payload["state"].pop("guides")

    rewrite_metadata(path, downgrade)
    after = session.load_session(path).state
    assert after.gb_max_index == 12
    assert after.gb_max_length == 150. and after.gb_tolerance == .1
    assert after.guides["enabled"] is has_guides
    np.testing.assert_array_equal(after.selected_points, before.selected_points)
