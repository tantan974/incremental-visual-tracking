"""Check appearance scores against dense covariance and simple reference cases."""

from dataclasses import replace
import json
import sys
from pathlib import Path
import unittest

import numpy as np


def load_section_four():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ivt_tracker
    return vars(ivt_tracker)


API = load_section_four()
AppearanceModel = API["AppearanceModel"]
TrackerConfig = API["TrackerConfig"]
initialize_appearance = API["initialize_appearance"]
appearance_log_likelihood = API["appearance_log_likelihood"]


class AppearanceLikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def test_gaussian_scores_match_dense_covariance_quadratic_form(self):
        basis, _ = np.linalg.qr(self.rng.normal(size=(5, 2)), mode="reduced")
        model = AppearanceModel(self.rng.normal(size=5), basis, np.array([3., 2.]), 10.)
        samples = self.rng.normal(size=(5, 7))
        config = TrackerConfig(use_robust_loss=False, noise_variance=.1)
        covariance = (
            basis @ np.diag([.9, .4]) @ basis.T
            + .1 * (np.eye(5) - basis @ basis.T)
        )
        expected = []
        for sample in samples.T:
            centered = sample - model.mean
            expected.append(-.5 * centered @ np.linalg.solve(covariance, centered))
        scores = appearance_log_likelihood(samples, model, config)
        self.assertEqual(scores.shape, (7,))
        self.assertEqual(scores.dtype, np.float64)
        np.testing.assert_allclose(scores, expected, atol=1e-12)

    def test_empty_basis_is_a_template_comparison(self):
        model = initialize_appearance(np.arange(6, dtype=float).reshape(2, 3) / 10)
        samples = np.column_stack((model.mean, model.mean + .2))
        scores = appearance_log_likelihood(
            samples, model, TrackerConfig(use_robust_loss=False, noise_variance=.25)
        )
        np.testing.assert_allclose(scores, [0., -.5 * 6 * .2**2 / .25], atol=1e-12)

    def test_zero_eigenvalues_and_small_counts_are_floored(self):
        basis = np.array([[1.], [0.], [0.]])
        samples = np.array([[.2], [0.], [0.]])
        config = TrackerConfig(use_robust_loss=False, noise_variance=.01)
        for value, count, expected in [(0., 50., -2.), (.2, .5, -.5)]:
            with self.subTest(singular_value=value, effective_count=count):
                model = AppearanceModel(np.zeros(3), basis, np.array([value]), count)
                scores = appearance_log_likelihood(samples, model, config)
                np.testing.assert_allclose(scores, [expected], atol=1e-12)
                self.assertTrue(np.all(np.isfinite(scores)))

    def test_robust_mode_applies_to_both_distance_terms(self):
        model = AppearanceModel(
            np.zeros(2), np.array([[1.], [0.]]), np.array([1.]), 4.
        )
        # First column is entirely inside the basis; second is entirely outside.
        samples = np.eye(2)
        config = TrackerConfig(use_robust_loss=True, robust_sigma=.2, noise_variance=.25)
        scores = appearance_log_likelihood(samples, model, config)
        expected = -.5 * (.2**2 / (.2**2 + 1)) / .25
        np.testing.assert_allclose(scores, [expected, expected], atol=1e-12)

    def test_robust_mode_limits_the_influence_of_one_corrupted_pixel(self):
        model = initialize_appearance(np.zeros((2, 2)))
        # Compare one outlier with a moderate mismatch across every pixel.
        samples = np.array([[1., .1], [0., .1], [0., .1], [0., .1]])
        gaussian = appearance_log_likelihood(
            samples, model, TrackerConfig(use_robust_loss=False)
        )
        robust = appearance_log_likelihood(samples, model, TrackerConfig(use_robust_loss=True))
        self.assertLess(gaussian[0], gaussian[1])
        self.assertGreater(robust[0], robust[1])
        self.assertGreater(robust[0], gaussian[0])

    def test_batch_scores_are_independent_and_empty_batches_are_supported(self):
        model = AppearanceModel(np.zeros(3), np.eye(3)[:, :1], np.array([2.]), 5.)
        samples = self.rng.normal(size=(3, 4))
        for robust in [False, True]:
            with self.subTest(robust=robust):
                config = TrackerConfig(use_robust_loss=robust)
                batch = appearance_log_likelihood(samples, model, config)
                individual = [
                    appearance_log_likelihood(samples[:, i:i + 1], model, config)[0]
                    for i in range(samples.shape[1])
                ]
                np.testing.assert_allclose(batch, individual, atol=1e-12)
                empty = appearance_log_likelihood(np.empty((3, 0)), model, config)
                self.assertEqual(empty.shape, (0,))

    def test_matching_patch_scores_above_increasing_perturbations(self):
        model = AppearanceModel(np.zeros(3), np.eye(3)[:, :1], np.array([2.]), 5.)
        samples = np.array([[0., .1, .2], [0., .1, .2], [0., 0., 0.]])
        for robust in [False, True]:
            with self.subTest(robust=robust):
                scores = appearance_log_likelihood(samples, model, TrackerConfig(use_robust_loss=robust))
                self.assertEqual(scores[0], 0)
                self.assertTrue(np.all(np.diff(scores) < 0))

    def test_full_basis_uses_only_within_subspace_distance(self):
        model = AppearanceModel(np.zeros(3), np.eye(3), np.array([4., 2., 1.]), 4.)
        scores = appearance_log_likelihood(
            np.full((3, 1), .5), model, TrackerConfig(use_robust_loss=False)
        )
        np.testing.assert_allclose(scores, [-.5 * (.25 / 4 + .25 / 1 + .25 / .25)])

    def test_invalid_samples_and_models_raise_value_errors(self):
        model = AppearanceModel(np.zeros(3), np.eye(3)[:, :1], np.array([1.]), 1.)
        for samples in [np.ones(3), np.ones((2, 4)), np.full((3, 2), np.nan)]:
            with self.subTest(sample_shape=samples.shape):
                with self.assertRaises(ValueError):
                    appearance_log_likelihood(samples, model, TrackerConfig())
        invalid_models = [
            replace(model, mean=np.full(3, np.inf)),
            replace(model, effective_count=0),
            replace(model, effective_count=np.nan),
            replace(model, singular_values=np.array([-1.])),
            replace(model, singular_values=np.array([np.nan])),
            replace(model, singular_values=np.ones(2)),
            replace(model, basis=np.ones((3, 1))),
        ]
        for index, invalid in enumerate(invalid_models):
            with self.subTest(invalid_model=index):
                with self.assertRaises(ValueError):
                    appearance_log_likelihood(np.ones((3, 2)), invalid, TrackerConfig())

    def test_scoring_preserves_samples_and_model(self):
        model = AppearanceModel(np.zeros(3), np.eye(3)[:, :1], np.array([2.]), 5.)
        samples = self.rng.normal(size=(3, 4))
        before = [samples.copy(), model.mean.copy(), model.basis.copy(), model.singular_values.copy()]
        appearance_log_likelihood(samples, model, TrackerConfig())
        for expected, actual in zip(before, [samples, model.mean, model.basis, model.singular_values]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(model.effective_count, 5.)


if __name__ == "__main__":
    unittest.main()
