"""Selected-cell strains, with physical acceptance checks."""

import unittest
import numpy as np
from dichromatic_map import cells as cell_ops, crystal, matching, strain as strain_ops
import math
from .helpers import rotation, fit_integer_cell, fcc395_cell, fcc22_diamond_pairs

MODELS = (("FCC", "100"), ("FCC", "110"), ("BCC", "100"), ("BCC", "110"),
          ("SC", "100"), ("SC", "110"))

class CrystalPhysicsTests(unittest.TestCase):
    def test_selected_cells_and_cubic_strain_tensors_all_models(self):
        for lattice, axis in MODELS:
            with self.subTest(lattice=lattice, axis=axis):
                options = dict(lattice=lattice, axis=axis)
                geometry = crystal.get_geometry(lattice, axis)
                angle = crystal.csl_angle_deg(4, 1, axis)
                exact = matching.exact_csl_cell(angle, **options)
                # At a 2% bound, matching 49 to 51 repeats forces both
                # grains to the limit in every in-plane direction.
                cell = fit_integer_cell(angle, 49 * exact.m1, 51 * exact.m2, **options)
                np.testing.assert_allclose(cell.f1, 1.02 * np.eye(2), atol=2e-12)
                np.testing.assert_allclose(cell.f2, .98 * np.eye(2), atol=2e-12)
                self.assertEqual((cell.lattice, cell.axis), (lattice, axis))
                b1, b2 = cell_ops.bases(angle, **options)
                np.testing.assert_allclose(
                    cell.f1 @ b1 @ cell.m1, cell.cell, atol=1e-9
                )
                np.testing.assert_allclose(
                    cell.f2 @ b2 @ cell.m2, cell.cell, atol=1e-9
                )
                self.assertLessEqual(cell.max_strain, 0.02 + 1e-10)
                for sign, f, e in zip(
                    (1, -1),
                    (cell.f1, cell.f2),
                    strain_ops.strain_tensors(cell, angle),
                ):
                    np.testing.assert_allclose(f, f.T, atol=1e-12)
                    self.assertGreater(np.min(np.linalg.eigvalsh(f)), 0)
                    np.testing.assert_allclose(e, e.T, atol=1e-12)
                    np.testing.assert_allclose(
                        e @ geometry.frame[:, 2], 0, atol=1e-12
                    )
                    for vector in np.array([[1, 2, 3], [-2, 1, 0], [1, 0, 0]]):
                        coordinates = vector @ geometry.frame
                        deformed = f @ rotation(sign * angle / 2) @ coordinates[:2]
                        length_squared = deformed @ deformed + coordinates[2] ** 2
                        self.assertAlmostEqual(
                            length_squared,
                            vector @ (np.eye(3) + 2 * e) @ vector,
                            places=10,
                        )

    def test_selected_shear_transforms_as_cubic_tensor(self):
        cell = fcc395_cell()
        frame = crystal.get_geometry("FCC", "110").frame
        for sign, f, e in zip((1, -1), (cell.f1, cell.f2), strain_ops.strain_tensors(cell, 39.5)):
            self.assertGreater(abs(f[0, 1]), 1e-4)
            cubic_to_xy = rotation(sign * 39.5 / 2) @ frame[:, :2].T
            expected = cubic_to_xy.T @ (f.T @ f - np.eye(2)) @ cubic_to_xy / 2
            np.testing.assert_allclose(e, expected, atol=1e-12)


class PhysicsTests(unittest.TestCase):
    def test_exact_cells_general_integer_rotations(self):
        # Include many nonpreset CSLs; the algorithm is not Sigma-specific.
        for m in range(1, 25):
            for k in range(math.floor(m / np.sqrt(2)) + 1):
                if math.gcd(m, k) != 1:
                    continue
                angle = float(np.degrees(2 * np.arctan2(np.sqrt(2) * k, m)))
                cell = matching.exact_csl_cell(angle)
                self.assertIsNotNone(cell, (m, k))
                sigma = m * m + 2 * k * k
                while sigma % 2 == 0:
                    sigma //= 2
                self.assertEqual(abs(cell_ops.determinant(cell.m1)), sigma)
                b1, b2 = cell_ops.bases(angle)
                np.testing.assert_allclose(b1 @ cell.m1, b2 @ cell.m2, atol=1e-8)
        for angle in (13.25, 39.5, 58.5, 90.0):
            self.assertIsNone(matching.exact_csl_cell(angle))

    def test_exact_csl_needs_no_strain(self):
        angle = np.degrees(2 * np.arctan2(np.sqrt(2), 4))
        exact = matching.exact_csl_cell(angle)
        best = fit_integer_cell(angle, exact.m1, exact.m2)
        self.assertLess(best.max_strain, 1e-10)
        self.assertEqual(best.atoms, (18, 18))

class SelectedStrainPhysicsTests(unittest.TestCase):
    def test_bounded_square_fit_finds_feasible_49_51_cells(self):
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        for angle, rotation_limit in ((0, 0), (0, 1), (2, 1)):
            with self.subTest(angle=angle, rotation_limit=rotation_limit):
                # Shifts must be genuine original lattice translations.
                vertices = np.stack([
                    uv @ (basis * size).T + basis @ offset
                    for basis, size, offset in zip(
                        cell_ops.bases(angle, "SC", "100"), (49, 51),
                        ([3, -2], [-4, 7]),
                    )
                ])
                before = vertices.copy()
                fit = strain_ops.strain_selected_cell(
                    vertices, angle, 2, "SC", "100",
                    max_rotation_deg=rotation_limit,
                )
                np.testing.assert_array_equal(vertices, before)
                self.assertLessEqual(fit.cell.max_strain, 0.02 + 1e-12)
                np.testing.assert_allclose(fit.stretches, [[1.02, 1.02], [.98, .98]],
                                           atol=2e-12, rtol=0)
                self.assertLessEqual(np.max(np.abs(fit.rotations_deg)), rotation_limit + 1e-9)
                self.assertLess(fit.residual, 1e-8)
                np.testing.assert_allclose(fit.vertices[0], fit.vertices[1], atol=1e-8)
                self.assertEqual(fit.cell.atoms, (49**2, 51**2))
                self.assertGreater(np.min(np.linalg.det([fit.cell.f1, fit.cell.f2])), 0)

    def test_bounded_square_fit_rejects_strain_or_rotation_infeasibility(self):
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        for angle, percent, rotation_limit in ((0, 1.9, 0), (2.2, 3, 1)):
            vertices = np.stack([
                uv @ (basis * size).T
                for basis, size in zip(cell_ops.bases(angle, "SC", "100"), (49, 51))
            ])
            before = vertices.copy()
            with self.assertRaisesRegex(ValueError, "No bounded fit found"):
                strain_ops.strain_selected_cell(
                    vertices, angle, percent, "SC", "100", max_rotation_deg=rotation_limit
                )
            np.testing.assert_array_equal(vertices, before)

    def test_compliant_selected_fit_never_runs_fallback(self):
        from unittest.mock import patch
        _, vertices = fcc22_diamond_pairs()
        expected = strain_ops.strain_selected_cell(vertices, 22, layer=1)
        with patch.object(strain_ops, "_bounded_selected_solution",
                          side_effect=AssertionError("Original compliant fit must be kept")):
            actual = strain_ops.strain_selected_cell(vertices, 22, layer=1)
        for field in ("f1", "f2", "cell"):
            np.testing.assert_array_equal(getattr(actual.cell, field), getattr(expected.cell, field))
        np.testing.assert_array_equal(actual.translations, expected.translations)
        np.testing.assert_array_equal(actual.vertices, expected.vertices)

    def test_sc_100_shifted_near_sigma5_four_pairs_fit_and_count(self):
        # Independent square-lattice construction: at cos(theta)=3/5 and
        # sin(theta)=4/5 these integer edge pairs become a common square.
        # A slight angle change needs small polar rotations, not large strain.
        angle = 53.12
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        integer_cells = (np.array([[2, 1], [-1, 2]]),
                         np.array([[2, -1], [1, 2]]))
        reference_origins = (np.array([3, -2]), np.array([-1, 2]))
        vertices = np.stack([
            (uv @ matrix.T + origin) @ rotation(sign * angle / 2).T
            for matrix, origin, sign in zip(integer_cells, reference_origins, (1, -1))
        ])
        fit = strain_ops.strain_selected_cell(
            vertices, angle, lattice="SC", axis="100", layer=0
        )
        self.assertLess(fit.cell.max_strain, 1e-7)
        self.assertGreater(np.max(np.abs(fit.rotations_deg)), 0.005)
        self.assertGreater(np.linalg.norm(fit.translations[0] - fit.translations[1]), 1)
        np.testing.assert_allclose(fit.vertices[0], fit.vertices[1], atol=1e-12)
        self.assertEqual(fit.cell.atoms, (5, 5))
        counts = cell_ops.count_cell_atoms(
            fit.vertices, angle, (fit.cell.f1, fit.cell.f2), "SC", "100",
            layer=0, translations=fit.translations
        )
        np.testing.assert_array_equal(counts.half_open, [[5], [5]])

    def test_fcc22_four_pairs_bulk_strain_and_rotation_are_separate(self):
        _, vertices = fcc22_diamond_pairs()
        before = vertices.copy()
        fit = strain_ops.strain_selected_cell(vertices, 22, layer=1)
        np.testing.assert_array_equal(vertices, before)
        np.testing.assert_allclose(fit.vertices[0], fit.vertices[1], atol=1e-12)
        self.assertAlmostEqual(100 * fit.cell.max_strain, 0.444310154, places=8)
        np.testing.assert_allclose(fit.rotations_deg, [0.168543, -0.168543], atol=1e-7)
        for g, f in enumerate((fit.cell.f1, fit.cell.f2)):
            t = np.deg2rad(fit.rotations_deg[g])
            r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            u = r.T @ f
            np.testing.assert_allclose(u, u.T, atol=1e-12)
            np.testing.assert_allclose(
                np.sort(np.linalg.eigvalsh(u)), np.sort(fit.stretches[g]), atol=1e-12
            )
            self.assertGreater(np.linalg.det(f), 0)
        counts = cell_ops.count_cell_atoms(
            fit.vertices,
            22,
            (fit.cell.f1, fit.cell.f2),
            layer=1,
            translations=fit.translations,
        )
        np.testing.assert_array_equal(counts.half_open, [[0, 40], [0, 40]])
        grains = [
            crystal.projected_columns(
                40, 40, sign * 11, deformation=f, translation=shift
            )
            for sign, f, shift in zip(
                (1, -1), (fit.cell.f1, fit.cell.f2), fit.translations
            )
        ]
        sites = matching.same_layer_coincidence_sites(*grains, 1e-6)[1]
        self.assertGreater(len(sites), 4)
        # Not merely four snapped endpoints: translated cells also coincide.
        target = fit.origin + fit.cell.cell @ [2, -1]
        self.assertLess(np.linalg.norm(sites - target, axis=1).min(), 1e-10)

    def test_shifted_non_a_layer_keeps_registration_and_counting(self):
        _, vertices = fcc22_diamond_pairs()
        for g, b in enumerate(cell_ops.bases(22)):
            vertices[g] += b @ [3, 1]
        fit = strain_ops.strain_selected_cell(vertices, 22, layer=1)
        self.assertGreater(
            np.linalg.norm(fit.translations[0] - fit.translations[1]), 0.01
        )
        np.testing.assert_allclose(fit.vertices[0], fit.vertices[1], atol=1e-12)
        counts = cell_ops.count_cell_atoms(
            fit.vertices,
            22,
            (fit.cell.f1, fit.cell.f2),
            layer=1,
            translations=fit.translations,
        )
        np.testing.assert_array_equal(counts.half_open, [[0, 40], [0, 40]])
        for g, sign in enumerate((1, -1)):
            points = crystal.projected_columns(
                20,
                20,
                sign * 11,
                center=fit.vertices[g].mean(axis=0),
                deformation=(fit.cell.f1, fit.cell.f2)[g],
                translation=fit.translations[g],
            )
            for vertex in fit.vertices[g]:
                self.assertLess(
                    np.linalg.norm(
                        points.positions[points.layers == 1] - vertex, axis=1
                    ).min(),
                    1e-10,
                )

    def test_limits_and_incompatible_fourth_corner_are_not_silently_applied(self):
        _, vertices = fcc22_diamond_pairs()
        for kwargs in (
            {"percent": 0.1},
            {"max_rotation_deg": 0.01},
            {"max_rotation_deg": 0},
            {"layer": 0},
        ):
            arguments = dict(layer=1)
            arguments.update(kwargs)
            with self.assertRaises(ValueError):
                strain_ops.strain_selected_cell(vertices, 22, **arguments)
        vertices[1, 2] += cell_ops.bases(22)[1][:, 0]
        with self.assertRaises(ValueError):
            strain_ops.strain_selected_cell(
                vertices, 22, 10, layer=1, max_rotation_deg=5
            )

    def test_bcc_near_sigma5_rotation_is_not_reported_as_strain(self):
        exact_angle = crystal.csl_angle_deg(2, 1, "100")
        exact = matching.exact_csl_cell(exact_angle, lattice="BCC", axis="100")
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        b1, b2 = cell_ops.bases(53.12, "BCC", "100")
        vertices = np.stack((uv @ (b1 @ exact.m1).T, uv @ (b2 @ exact.m2).T))
        fit = strain_ops.strain_selected_cell(
            vertices, 53.12, lattice="BCC", axis="100"
        )
        self.assertLess(fit.cell.max_strain, 1e-7)
        self.assertGreater(np.max(np.abs(fit.rotations_deg)), 0.005)
        self.assertLess(fit.residual, 1e-12)

    def test_exact_identity_all_axes_with_pure_strain(self):
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        for lattice in ("FCC", "BCC", "SC"):
            for axis in ("100", "110", "111", "112", "1 -1 3"):
                angle = min(
                    crystal.csl_presets(axis), key=lambda p: (p.sigma, p.angle_deg)
                ).angle_deg
                cell = matching.exact_csl_cell(angle, lattice=lattice, axis=axis)
                bases = cell_ops.bases(angle, lattice, axis)
                vertices = np.stack(
                    [uv @ (b @ m).T for b, m in zip(bases, (cell.m1, cell.m2))]
                )
                fit = strain_ops.strain_selected_cell(
                    vertices, angle, lattice=lattice, axis=axis, max_rotation_deg=0
                )
                np.testing.assert_allclose(fit.cell.f1, np.eye(2), atol=1e-10)
                np.testing.assert_allclose(fit.cell.f2, np.eye(2), atol=1e-10)
