"""Particle-filter checks and synthetic end-to-end tracking examples."""

import json
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np


def load_tracker():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ivt_tracker
    return vars(ivt_tracker)


API = load_tracker()
TrackerConfig = API["TrackerConfig"]
normalize_log_weights = API["normalize_log_weights"]
systematic_resample = API["systematic_resample"]
sample_particles = API["sample_particles"]
state_to_affine = API["state_to_affine"]
run_tracker = API["run_tracker"]


class ParticleFilterTests(unittest.TestCase):
    def test_log_weight_normalization_is_stable_and_skips_invalid_candidates(self):
        weights = normalize_log_weights(np.array([-10000., -10001., -np.inf]))
        expected = np.array([1., np.exp(-1), 0.])
        expected /= expected.sum()
        np.testing.assert_allclose(weights, expected)
        self.assertEqual(weights[2], 0.)
        self.assertAlmostEqual(weights.sum(), 1.)

    def test_invalid_log_weight_vectors_fail_explicitly(self):
        for values in [np.empty(0), np.ones((2, 2)), np.array([np.nan]), np.array([np.inf])]:
            with self.assertRaises(ValueError):
                normalize_log_weights(values)
        with self.assertRaises(RuntimeError):
            normalize_log_weights(np.array([-np.inf, -np.inf]))

    def test_systematic_resampling_matches_the_worked_example(self):
        rng = Mock()
        rng.random.return_value = .08  # First position is .08 / 4 = .02.
        indices = systematic_resample(np.array([.1, .2, .6, .1]), 4, rng)
        np.testing.assert_array_equal(indices, [0, 1, 2, 2])
        self.assertEqual(indices.dtype, np.int64)

    def test_zero_weight_particles_are_skipped_even_at_cdf_boundaries(self):
        rng = Mock()
        rng.random.return_value = 0.
        indices = systematic_resample(np.array([0., .5, 0., .5, 0.]), 4, rng)
        np.testing.assert_array_equal(indices, [1, 1, 3, 3])

    def test_resampling_supports_single_parents_and_different_population_sizes(self):
        rng = np.random.default_rng(7)
        np.testing.assert_array_equal(systematic_resample(np.ones(1), 17, rng), np.zeros(17))
        np.testing.assert_array_equal(systematic_resample(np.ones(5), 5, rng), np.arange(5))
        indices = systematic_resample(np.array([0., 1., 0.]), 9, rng)
        np.testing.assert_array_equal(indices, np.ones(9))

    def test_resampling_is_invariant_to_weight_scale(self):
        weights = np.array([1., 2., 6., 1.])
        first = systematic_resample(weights, 23, np.random.default_rng(9))
        second = systematic_resample(weights / 10, 23, np.random.default_rng(9))
        np.testing.assert_array_equal(first, second)
        huge = systematic_resample(np.array([1e308, 1e308]), 2, np.random.default_rng(9))
        np.testing.assert_array_equal(huge, [0, 1])

    def test_expected_parent_counts_follow_the_weights(self):
        weights = np.array([.05, .15, .7, .1])
        rng = np.random.default_rng(2026)
        totals = np.zeros(4)
        trials = 2000
        for _ in range(trials):
            indices = systematic_resample(weights, 7, rng)
            totals += np.bincount(indices, minlength=4)
        np.testing.assert_allclose(totals / trials, 7 * weights, atol=.06, rtol=0)

    def test_resampling_rejects_invalid_weights_and_sample_counts(self):
        rng = np.random.default_rng(0)
        for weights in [np.empty(0), np.ones((2, 2)), np.zeros(2), np.array([-1., 2.]),
                        np.array([np.nan]), np.array([np.inf])]:
            with self.assertRaises(ValueError):
                systematic_resample(weights, 4, rng)
        for count in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                systematic_resample(np.ones(2), count, rng)

    def test_zero_motion_copies_selected_parents_without_changing_inputs(self):
        parents = np.array([[20., 30., .1, 15., .8, .2], [40., 50., -.2, 25., .6, -.3]])
        before = parents.copy()
        weights = np.array([0., 1.])
        config = TrackerConfig(num_particles=7, motion_std=(0.,) * 6)
        proposed = sample_particles(parents, weights, config, np.random.default_rng(2))
        np.testing.assert_allclose(proposed, np.repeat(parents[1:2], 7, axis=0))
        np.testing.assert_array_equal(parents, before)
        np.testing.assert_array_equal(weights, [0., 1.])
        self.assertFalse(np.shares_memory(proposed, parents))

    def test_motion_is_reproducible_and_duplicated_parents_get_distinct_noise(self):
        parent = np.array([[50., 40., 0., 30., .8, 0.]])
        config = TrackerConfig(num_particles=30)
        first = sample_particles(parent, np.ones(1), config, np.random.default_rng(11))
        second = sample_particles(parent, np.ones(1), config, np.random.default_rng(11))
        third = sample_particles(parent, np.ones(1), config, np.random.default_rng(12))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))
        self.assertGreater(np.unique(first, axis=0).shape[0], 1)

    def test_motion_uses_independent_gaussians_with_the_configured_standard_deviations(self):
        std = np.array([2., 3., .02, .5, .01, .03])
        parent = np.array([[100., 100., 0., 100., 1., 0.]])
        config = TrackerConfig(num_particles=20000, motion_std=tuple(std))
        proposed = sample_particles(parent, np.ones(1), config, np.random.default_rng(2026))
        standardized = (proposed - parent) / std
        np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=.04)
        np.testing.assert_allclose(standardized.std(axis=0), 1, atol=.04)
        correlations = np.corrcoef(standardized, rowvar=False)
        np.testing.assert_allclose(correlations - np.eye(6), 0, atol=.04)

    def test_positive_sizes_and_angle_wrapping(self):
        parent = np.array([[30., 30., 4 * np.pi + .25, 1., .5, 4 * np.pi + .2]])
        zero_config = TrackerConfig(num_particles=1, motion_std=(0.,) * 6)
        wrapped = sample_particles(parent, np.ones(1), zero_config, np.random.default_rng(0))
        np.testing.assert_allclose(wrapped[0, [2, 5]], [.25, .2], atol=1e-12)
        np.testing.assert_allclose(state_to_affine(parent[0]), state_to_affine(wrapped[0]), atol=1e-12)
        rng = Mock()
        rng.random.return_value = 0.
        rng.normal.return_value = np.array([[0., 0., 0., -10., -10., 0.]])
        clipped = sample_particles(parent, np.ones(1), zero_config, rng)
        np.testing.assert_allclose(clipped[0, 3:5], [1e-6, 1e-6])

    def test_invalid_parent_arrays_are_rejected(self):
        config = TrackerConfig(num_particles=2)
        rng = np.random.default_rng(0)
        valid = np.array([[30., 30., 0., 10., .5, 0.]])
        for parents in [np.empty((0, 6)), np.ones((2, 5)), np.full((1, 6), np.nan),
                        np.array([[30., 30., 0., 0., .5, 0.]])]:
            with self.assertRaises(ValueError):
                sample_particles(parents, np.ones(len(parents)), config, rng)
        with self.assertRaises(ValueError):
            sample_particles(valid, np.ones(2), config, rng)


class TrackerIntegrationTests(unittest.TestCase):
    def test_stationary_target_runs_through_particle_scoring_and_pca_updates(self):
        y, x = np.indices((16, 16))
        frames = []
        for index in range(6):
            frame = np.zeros((64, 80), dtype=np.uint8)
            frame[18:34, 20:36] = 80 + (x + 2 * y) % 80 + 4 * index
            frames.append(frame)
        for robust in [False, True]:
            with self.subTest(robust=robust):
                config = TrackerConfig(
                    patch_shape=(16, 16), num_particles=12, batch_size=2,
                    max_components=4, motion_std=(0.,) * 6, use_robust_loss=robust,
                )
                results = list(run_tracker(frames, (19.5, 17.5, 16., 16.), config))
                self.assertEqual(len(results), len(frames))
                self.assertEqual([result.frame_index for result in results], list(range(6)))
                self.assertIsNone(results[0].best_log_likelihood)
                for result in results[1:]:
                    np.testing.assert_allclose(result.estimate, results[0].estimate)
                    self.assertTrue(np.isfinite(result.best_log_likelihood))
                    self.assertEqual(result.corners.shape, (4, 2))
                self.assertGreater(results[2].num_components, 0)
                self.assertLessEqual(results[-1].num_components, config.max_components)

    def test_translating_textured_target_stays_near_known_positions(self):
        rng = np.random.default_rng(7)
        texture = rng.integers(50, 230, size=(16, 20), dtype=np.uint8)
        frames = []
        for index in range(12):
            frame = np.full((72, 96), 20, dtype=np.uint8)
            frame[20:36, 20 + index:40 + index] = texture
            frames.append(frame)
        config = TrackerConfig(
            patch_shape=(16, 20), num_particles=160, batch_size=3, max_components=4,
            motion_std=(1.5, .7, 0., 0., 0., 0.), use_robust_loss=False, seed=8,
        )
        results = list(run_tracker(frames, (19.5, 19.5, 20., 16.), config))
        predicted = np.array([result.estimate[:2] for result in results])
        expected = np.column_stack((29.5 + np.arange(12), np.full(12, 27.5)))
        errors = np.linalg.norm(predicted - expected, axis=1)
        self.assertLess(float(np.median(errors)), 2.)
        self.assertLess(float(errors[-1]), 3.)
        self.assertGreater(results[-1].num_components, 0)


if __name__ == "__main__":
    unittest.main()
