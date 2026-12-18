import unittest

import numpy as np

from app.roop.engine3d.poisson_solver import solve_screened_poisson


class ScreenedPoissonTests(unittest.TestCase):
    def test_manufactured_2d_solution_has_small_residual(self):
        y, x = np.mgrid[:9, :11]
        exact = (0.3 * x - 0.2 * y + 0.01 * x * y).astype(np.float64)
        source = exact.copy()
        target = exact.copy()
        support = np.zeros_like(exact, dtype=bool)
        support[2:7, 2:9] = True
        fixed = ~support
        result = solve_screened_poisson(source, target, support.astype(float), fixed, 0.0)
        np.testing.assert_allclose(result.image[support], exact[support], atol=1e-6)
        self.assertLessEqual(result.residual, 1e-6)
        self.assertTrue(result.converged)

    def test_1d_gradient_sign_and_dirichlet_boundary(self):
        source = np.array([[0.0, 2.0, 5.0, 9.0]])
        target = np.array([[0.0, 0.0, 0.0, 9.0]])
        fixed = np.array([[True, False, False, True]])
        result = solve_screened_poisson(source, target, np.ones_like(source), fixed, 0.0)
        np.testing.assert_allclose(result.image, [[0.0, 2.0, 5.0, 9.0]], atol=1e-10)

    def test_disconnected_supported_islands_are_independently_anchored(self):
        target = np.tile(np.arange(9, dtype=np.float64), (5, 1))
        source = target.copy()
        support = np.zeros_like(target, dtype=bool)
        support[2, 1:3] = True
        support[2, 6:8] = True
        result = solve_screened_poisson(source, target, support.astype(float), ~support, 0.0)
        np.testing.assert_allclose(result.image[2, [1, 2, 6, 7]], [1, 2, 6, 7], atol=1e-10)

    def test_unscreened_unanchored_component_is_rejected(self):
        image = np.zeros((3, 4), dtype=np.float64)
        with self.assertRaises(np.linalg.LinAlgError):
            solve_screened_poisson(image, image, np.ones_like(image), np.zeros_like(image, dtype=bool), 0.0)

    def test_screening_resolves_unanchored_component(self):
        source = np.full((3, 4), 2.0)
        target = np.full((3, 4), 7.0)
        result = solve_screened_poisson(source, target, np.ones_like(source), np.zeros_like(source, dtype=bool), 1.0)
        np.testing.assert_allclose(result.image, 2.0)
        self.assertLessEqual(result.residual, 1e-6)

    def test_invalid_mu_and_nonfinite_inputs_are_rejected(self):
        image = np.zeros((2, 2))
        support = np.array([[1.0, 0.0], [0.0, 0.0]])
        fixed = np.array([[False, True], [True, True]])
        for mu in (-1.0, np.nan, np.inf, np.array([[0.0, -1.0], [0.0, 0.0]])):
            with self.subTest(mu=mu), self.assertRaises(ValueError):
                solve_screened_poisson(image, image, support, fixed, mu)
        bad = image.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            solve_screened_poisson(bad, image, support, fixed, 1.0)

    def test_constant_equal_images_return_unchanged(self):
        image = np.full((4, 6, 3), 0.375, dtype=np.float32)
        result = solve_screened_poisson(image, image, np.ones((4, 6)), np.zeros((4, 6), dtype=bool), 1.0)
        np.testing.assert_array_equal(result.image, image)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.residual, 0.0)
    def test_single_pixel_is_screened_or_rejected_when_unanchored(self):
        source = np.array([[2.0]])
        target = np.array([[7.0]])
        support = np.ones((1, 1))
        fixed = np.zeros((1, 1), dtype=bool)
        result = solve_screened_poisson(source, target, support, fixed, 1.0)
        np.testing.assert_allclose(result.image, [[2.0]])
        self.assertLessEqual(result.residual, 1e-6)
        with self.assertRaises(np.linalg.LinAlgError):
            solve_screened_poisson(source, target, support, fixed, 0.0)

    def test_zero_channel_images_are_rejected(self):
        image = np.empty((2, 3, 0))
        with self.assertRaises(ValueError):
            solve_screened_poisson(
                image, image, np.ones((2, 3)), np.zeros((2, 3), dtype=bool), 1.0
            )


if __name__ == "__main__":
    unittest.main()
