"""Check repaired scientific edge cases in Native and the deployed WASM core."""

import inspect


def run_core_contracts(bridge=None):
    """Independent small oracles; this function also runs verbatim in Pyodide."""
    import numpy as np
    from dichromatic_map import cells, crystal, matching, strain

    from dichromatic_map.guides import crystal_guides
    from dichromatic_map.boundary import boundary_options, index_boundary
    from dichromatic_map.recurrence import recurrence
    from dichromatic_map.symmetry_cells import symmetry_cells
    from dichromatic_map.registry import registry
    from dichromatic_map.primary import primary
    from dichromatic_map.secondary import secondary

    # In the [110] frame e_x = [-1 1 0]/sqrt(2), e_y = [0 0 1].
    # The two {111} traces have slopes ±sqrt(2). A simple xy shear
    # takes the initially vertical (1 -1 0) trace to [0.2, 1].
    guides = crystal_guides(crystal.bicrystal(), 0, [np.eye(2), [[1, .2], [0, 1]]])
    slopes = sorted(y/x for g in guides if g["grain"] == 0 and g["family"] == "111"
                    for x, y in [g["vector"]])
    assert np.allclose(slopes, [-np.sqrt(2), np.sqrt(2)], rtol=0, atol=1e-12)
    sheared = next(g for g in guides if g["grain"] == 1 and g["family"] == "110")
    x, y = sheared["vector"]
    assert abs(x - .2*y) < 1e-12

    pair = crystal.bicrystal()
    gradients = [np.eye(2)] * 2
    options = boundary_options(pair, 22, gradients, "families", family1="111", family2="331")
    assert len(options) == 4 and abs(options[0]["gap"] - 0.00171367445) < 1e-10
    line = [[0., 0.], options[0]["middle"]]
    indexed = index_boundary(pair, 22, gradients, line)
    nearest = [item["candidates"][0] for item in indexed["grains"]]
    assert [item["plane"] for item in nearest] == ["(1 −1 1)", "(3 −3 1)"]
    assert np.allclose([item["repeat"] for item in nearest], np.sqrt([6, 38])/2, rtol=0, atol=1e-12)

    # Aligning traces removes the angular gap while leaving the two
    # unequal Bravais steps unchanged, even for the second-ranked solution.
    a, b = np.degrees(np.arctan([np.sqrt(2), 3*np.sqrt(2)]))
    for option, angle in zip(options[:2], (b - a, 180 - a - b)):
        alignment = option["alignment"]
        assert abs(alignment["angle"] - angle) < 1e-12
        exact = index_boundary(pair, alignment["angle"], gradients, [[0., 0.], alignment["vector"]])
        for grain, plane, length in zip(exact["grains"], option["planes"], np.sqrt([6, 38])/2):
            best = grain["candidates"][0]
            assert best["plane"] == plane and abs(best["deviation"]) < 1e-12
            assert abs(best["repeat"] - length) < 1e-12
    assert all(o["alignment"]["angle"] is None for o in options[2:])

    scan = recurrence(pair, 22, gradients, line)
    assert len(scan["matches"]) == 14
    row = scan["matches"][0]
    assert abs(row["length"] - 6.14406918065) < 1e-10
    assert abs(row["error"] - .020345030486) < 1e-10
    assert row["step1"] == "5 × a₁/2 [−1 1 2]" and row["step2"] == "2 × a₂/2 [−1 1 6]"
    assert (row["m"], row["n"]) == (5, 2) and row["label"].startswith("5 ∶ 2 · ")
    assert scan["matches"][1]["label"].startswith("10 ∶ 4 · ")
    assert abs(row["ratio"] - 5*np.sqrt(6)/(2*np.sqrt(38))) < 1e-12
    assert abs(row["separation"] - np.linalg.norm(np.subtract(row["v1"], row["v2"]))) < 1e-12
    assert np.allclose(scan["error"], np.maximum(scan["d1"], scan["d2"]), atol=1e-12, rtol=0)
    cells_by_symmetry = symmetry_cells(pair, 22., gradients, line, row)["candidates"]
    assert len(cells_by_symmetry) == 2
    for candidate, sign in zip(cells_by_symmetry, (1, -1)):
        assert candidate["atoms"] == [40, 40] and all(candidate["paired"])
        vertices = np.asarray(candidate["vertices"])
        np.testing.assert_allclose(vertices[:, 3], sign * vertices[::-1, 1] * [1., -1.], atol=1e-12)
        np.testing.assert_allclose(vertices[:, 2], vertices[:, 1] + vertices[:, 3], atol=1e-12)

    # A quarter-spacing rigid shift in a finite SC strip must leave the
    # final G1 atom unmatched, with no pairing to a site outside the strip.
    square = crystal.bicrystal("SC", "100")
    for mode in ("mutual", "directed", "ordered"):
        strip = registry(square, 0., gradients, [[0., 0.], [1., 0.]], length=4,
                         width=.05, translations=[[0., 0.], [.25, 0.]], mode=mode)
        assert len(strip["pairs"]) == 4 and len(strip["unmatched"]) == 1
        assert all(abs(r["dt"] + .25) < 1e-12 and r["dz"] == 0 for r in strip["pairs"])
    anchored = registry(pair, 22., gradients, line, reference=row)
    assert np.allclose(anchored["reference_delta"], [row["parallel"], row["normal"]])
    assert np.linalg.norm(anchored["reference_delta"]) <= 2 * row["error"] + 1e-12

    budget = primary(pair, 22., gradients, line, row)
    assert [p["counts"] for p in budget["planes"]] == [[-10, -8], [0, 4]]
    assert [p["intersections"] for p in budget["planes"]] == [[10, 7], [0, 3]]
    assert budget["closure"] == [1.5, -1.5, 1.]
    for sol in budget["solutions"]:
        total = sum(np.array(i["half"])*i["count"] for i in sol["terms"])
        assert np.array_equal(total, [3, -3, 2])

    projected = secondary(pair, 22., gradients, line, row)
    fixed = secondary(pair, 22., gradients, line, row, mode="strict")
    assert projected["factor"] == 20 and projected["witness"] == ["3/2", "1/2"]
    assert abs(projected["spacing"] - 46.38670506239) < 1e-9
    assert abs(projected["height"] - np.sqrt(2)/4) < 1e-12
    assert fixed["factor"] == 10 and fixed["spacing"] == 2*projected["spacing"]
    exact = recurrence(square, 0., gradients, [[0., 0.], [1., 0.]], 5, 0)["matches"][0]
    assert secondary(square, 0., gradients, [[0., 0.], [1., 0.]], exact)["spacing"] is None

    def grain(points):
        return crystal.ProjectedGrain(
            points, np.zeros(len(points), dtype=np.int16),
            np.zeros((len(points), 3), dtype=np.int64), layer_count=1,
        )

    matrix = np.diag(np.array([3_100_000_000, 3_100_000_000], dtype=np.int64))
    count = cells.determinant(matrix)
    assert count == 3_100_000_000 ** 2, "integer determinant overflowed"

    polygon = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    try:
        cells.cell_membership([[np.nan, 0.]], polygon)
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite membership input was silently accepted")

    first = np.array([[-32., 0.], [1.8e-6, 0.]], dtype=np.float32)
    second = np.array([[2.7e-6, 0.]], dtype=np.float32)
    assert np.hypot(*(first[1].astype(float) - second[0].astype(float))) < 1e-6
    sites = matching.same_layer_coincidence_sites(grain(first), grain(second), 1e-6)
    assert len(sites[0]) == 1, "float32 bin arithmetic lost a valid coincidence"

    pairs = matching.local_near_pairs(
        grain(np.array([[0., 0.]])), grain(np.array([[5e-201, 0.]])),
        distance=1e-200, exact_tolerance=0,
    )
    assert len(pairs.first) == 1, "a nonzero near pair underflowed to coincidence"
    assert pairs.distances[0] == 5e-201, "near-pair readout underflowed"

    center = np.array([1e12 + .2, 0.])
    generated = crystal.projected_columns(2, 2, 0, center=tuple(center),
                                           lattice="SC", axis="100")
    expected = np.array([[1e12 + x, y] for y in (-1., 0., 1.) for x in (0., 1.)])
    ordered = np.lexsort((generated.positions[:, 0], generated.positions[:, 1]))
    assert np.array_equal(generated.positions[ordered], expected), "crop escaped its local view"

    vertices = np.stack([polygon * side + 60_000_000 for side in (49, 51)])
    fitted = strain.strain_selected_cell(vertices, 0, 2, "SC", "100", max_rotation_deg=0)
    assert fitted.residual <= 1e-8, "translation broke a feasible bounded fit"
    assert fitted.cell.atoms == (49 ** 2, 51 ** 2)
    assert np.allclose(fitted.stretches, [[1.02, 1.02], [.98, .98]], rtol=0, atol=2e-12)
    for index, deformation in enumerate((fitted.cell.f1, fitted.cell.f2)):
        regenerated = crystal.projected_columns(54, 54, 0,
            center=tuple(fitted.vertices[index].mean(axis=0)), lattice="SC", axis="100",
            deformation=deformation, translation=fitted.translations[index])
        for point in fitted.vertices[index]:
            assert np.min(np.hypot(*(regenerated.positions - point).T)) <= 1e-8, "fitted atoms did not regenerate"
    result = {"guideLabels": [g["direction"] for g in guides], "determinant": str(count), "membershipRejectsNonfinite": True,
            "float32Coincidences": len(sites[0]), "tinyNearPairs": len(pairs.first),
            "cropPoints": len(generated.positions),
            "translatedFitAtoms": list(fitted.cell.atoms)}
    if bridge is not None:
        matrix = np.diag(np.array([3_100_000_000, 1], dtype=np.int64))
        cell = cells.StrainedCell(matrix, matrix.copy(), np.eye(2), np.eye(2),
                                 matrix.astype(float), 0, "SC", "100")
        restored = bridge["_from_cell"](bridge["_cell"](cell), "SC", "100")
        assert restored.m1.dtype == np.dtype(np.int64), "browser restoration used platform-width integers"
        assert np.array_equal(restored.m1, matrix) and restored.atoms == cell.atoms
        request = {"atoms":[{"position":[0,0],"grain":0,"layer":0,"half_indices":[0,0,0]},
                            {"position":[1,0],"grain":0,"layer":0,"half_indices":[2,0,0]}],
                   "lattice":"FCC", "axis":"110", "angle":22,
                   "deformations":[np.eye(2).tolist(),np.eye(2).tolist()], "axial_repeat":1.5}
        try:
            bridge["_vector"](request)
        except ValueError:
            pass
        else:
            raise AssertionError("browser vector entry truncated a fractional axial repeat")
        result["webInt64Restored"] = True
        result["webRejectsFractionalRepeat"] = True
    return result


def check_core_contracts(page, runtime_url, archive_url, bridge_source):
    """Load the actual deployed archive into an isolated test-only Worker."""
    native_bridge = {}
    exec(compile(bridge_source, "deployed_web_bridge.py", "exec"), native_bridge)
    expected = run_core_contracts(native_bridge)
    source = inspect.getsource(run_core_contracts)
    result = page.evaluate("""async ({runtime, archive, source, bridge}) => {
      const code = String.raw`self.onmessage = async ({data}) => {
        try {
          const {loadPyodide} = await import(data.runtime + 'pyodide.mjs');
          const py = await loadPyodide({indexURL: data.runtime});
          await py.loadPackage('numpy');
          const response = await fetch(data.archive);
          if (!response.ok) throw new Error('Cannot load the deployed core archive');
          py.FS.writeFile('/core.zip', new Uint8Array(await response.arrayBuffer()));
          py.runPython("import sys; sys.path.insert(0, '/core.zip')");
          py.runPython(data.bridge);
          const result = py.runPython('import json\\n' + data.source + '\\njson.dumps(run_core_contracts(globals()))');
          self.postMessage({result: JSON.parse(result)});
        } catch (error) { self.postMessage({error: String(error)}); }
      };`;
      const url = URL.createObjectURL(new Blob([code], {type: 'text/javascript'}));
      const worker = new Worker(url, {type: 'module'});
      try {
        return await new Promise((resolve, reject) => {
          worker.onmessage = ({data}) => data.error ? reject(new Error(data.error)) : resolve(data.result);
          worker.onerror = event => reject(new Error(event.message));
          worker.postMessage({runtime, archive, source, bridge});
        });
      } finally { worker.terminate(); URL.revokeObjectURL(url); }
    }""", {"runtime": runtime_url, "archive": archive_url, "source": source, "bridge":bridge_source})
    assert result == expected, (result, expected)
    return result
