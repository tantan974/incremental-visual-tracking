"""Check the notebook's PCA implementation against independent batch references.

Run with: python3 -m unittest discover -s tests -v
"""

import json
import sys
from pathlib import Path
import unittest

import numpy as np


def load_section_three():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ivt_tracker
    return vars(ivt_tracker)


API = load_section_three()
AppearanceModel = API["AppearanceModel"]
TrackerConfig = API["TrackerConfig"]
initialize_appearance = API["initialize_appearance"]
build_mean_corrected_batch = API["build_mean_corrected_batch"]
incremental_pca_update = API["incremental_pca_update"]


def batch_model(samples):
    """Reference PCA computed directly from all available sample columns."""
    mean = samples.mean(axis=1)
    centered = samples - mean[:, None]
    basis, values, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(float).eps * max(centered.shape) * values[0]
    keep = values > tolerance
    return AppearanceModel(mean, basis[:, keep], values[keep], float(samples.shape[1]))


def scatter(model):
    scaled_basis = model.basis * model.singular_values
    return scaled_basis @ scaled_basis.T


class IncrementalPCATests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)

    def assert_orthonormal(self, model):
        k = model.basis.shape[1]
        np.testing.assert_allclose(model.basis.T @ model.basis, np.eye(k), atol=1e-12)
        self.assertTrue(np.all(np.diff(model.singular_values) <= 0))
        self.assertTrue(np.all(np.isfinite(model.singular_values)))

    def test_initialization_copies_patch_and_starts_with_empty_basis(self):
        patch = np.arange(6, dtype=float).reshape(2, 3)
        model = initialize_appearance(patch)
        patch[:] = -1
        np.testing.assert_array_equal(model.mean, np.arange(6))
        self.assertEqual(model.basis.shape, (6, 0))
        self.assertEqual(model.singular_values.shape, (0,))
        self.assertEqual(model.effective_count, 1)

    def test_mean_correction_hand_calculated_example(self):
        model = batch_model(np.array([[2., 4.]]))
        new_samples = np.array([[8., 10.]])
        for f, mean, count, correction in [
            (1., 6., 4., 6.),
            (.5, 7., 3., np.sqrt(24.)),
            (0., 9., 2., 0.),
        ]:
            with self.subTest(forgetting_factor=f):
                augmented, updated_mean, updated_count = build_mean_corrected_batch(
                    model, new_samples, f
                )
                np.testing.assert_allclose(augmented, [[-1, 1, correction]])
                np.testing.assert_allclose(updated_mean, [mean])
                self.assertEqual(updated_count, count)

    def test_no_forgetting_matches_batch_pca_after_each_update(self):
        samples = self.rng.normal(size=(7, 31)) + np.linspace(-2, 2, 31)
        config = TrackerConfig(max_components=7, forgetting_factor=1)
        model = initialize_appearance(samples[:, :1])
        end = 1
        for batch_size in [1, 5, 3, 7, 14]:
            model = incremental_pca_update(model, samples[:, end:end + batch_size], config)
            end += batch_size
            reference = batch_model(samples[:, :end])
            np.testing.assert_allclose(model.mean, reference.mean, atol=1e-12)
            np.testing.assert_allclose(model.singular_values, reference.singular_values, atol=1e-11)
            np.testing.assert_allclose(scatter(model), scatter(reference), atol=1e-10)
            np.testing.assert_allclose(
                model.basis @ model.basis.T,
                reference.basis @ reference.basis.T,
                atol=1e-11,
            )
            self.assertEqual(model.effective_count, end)
            self.assert_orthonormal(model)

    def test_rank_deficient_stream_does_not_gain_extra_directions(self):
        directions, _ = np.linalg.qr(self.rng.normal(size=(8, 2)), mode="reduced")
        samples = self.rng.normal(size=(8, 1)) + directions @ self.rng.normal(size=(2, 41))
        config = TrackerConfig(max_components=8, forgetting_factor=1)
        model = initialize_appearance(samples[:, :1])
        for start in range(1, samples.shape[1], 5):
            model = incremental_pca_update(model, samples[:, start:start + 5], config)
            self.assertLessEqual(model.basis.shape[1], 2)
            self.assert_orthonormal(model)
        reference = batch_model(samples)
        np.testing.assert_allclose(scatter(model), scatter(reference), atol=1e-10)

    def test_constant_patches_keep_an_empty_basis(self):
        for f in [0., .95, 1.]:
            with self.subTest(forgetting_factor=f):
                model = initialize_appearance(np.full((2, 3), .1))
                config = TrackerConfig(max_components=6, forgetting_factor=f)
                expected_count = 1.
                for _ in range(10):
                    model = incremental_pca_update(model, np.full((6, 5), .1), config)
                    expected_count = f * expected_count + 5
                    self.assertEqual(model.basis.shape, (6, 0))
                    self.assertEqual(model.singular_values.size, 0)
                    self.assertAlmostEqual(model.effective_count, expected_count)
                    np.testing.assert_allclose(model.mean, .1)

    def test_batch_inside_existing_subspace_does_not_expand_basis(self):
        model = AppearanceModel(
            mean=np.zeros(3),
            basis=np.array([[1.], [0.], [0.]]),
            singular_values=np.array([2.]),
            effective_count=4.,
        )
        samples = np.array([[1., 2., -3.], [0., 0., 0.], [0., 0., 0.]])
        updated = incremental_pca_update(model, samples, TrackerConfig(forgetting_factor=1))
        self.assertEqual(updated.basis.shape, (3, 1))
        np.testing.assert_allclose(scatter(updated), np.diag([18., 0., 0.]), atol=1e-12)
        self.assert_orthonormal(updated)

    def test_forgetting_matches_direct_scatter_recurrence(self):
        old_samples = self.rng.normal(size=(4, 13))
        new_samples = self.rng.normal(size=(4, 3)) + 2
        old = batch_model(old_samples)
        new_mean = new_samples.mean(axis=1)
        centered_new = new_samples - new_mean[:, None]
        for f in [0., .35, .95, 1.]:
            with self.subTest(forgetting_factor=f):
                updated = incremental_pca_update(
                    old, new_samples, TrackerConfig(max_components=4, forgetting_factor=f)
                )
                old_count = f * old.effective_count
                total = old_count + new_samples.shape[1]
                delta = new_mean - old.mean
                expected = (
                    f**2 * scatter(old)
                    + centered_new @ centered_new.T
                    + old_count * new_samples.shape[1] / total * np.outer(delta, delta)
                )
                np.testing.assert_allclose(scatter(updated), expected, atol=1e-10)
                np.testing.assert_allclose(
                    updated.mean,
                    (old_count * old.mean + new_samples.shape[1] * new_mean) / total,
                    atol=1e-12,
                )
                self.assertEqual(updated.effective_count, total)
                self.assert_orthonormal(updated)

    def test_zero_forgetting_resets_to_new_batch_even_for_single_sample(self):
        old = batch_model(self.rng.normal(size=(6, 15)))
        config = TrackerConfig(max_components=6, forgetting_factor=0)
        for count in [1, 4]:
            with self.subTest(batch_size=count):
                samples = self.rng.normal(size=(6, count)) + 3
                updated = incremental_pca_update(old, samples, config)
                reference = batch_model(samples)
                np.testing.assert_allclose(updated.mean, reference.mean, atol=1e-12)
                np.testing.assert_allclose(scatter(updated), scatter(reference), atol=1e-11)
                self.assertEqual(updated.effective_count, count)
                self.assertEqual(updated.basis.shape, reference.basis.shape)

    def test_truncation_keeps_leading_batch_components(self):
        samples = self.rng.normal(size=(7, 20))
        old = batch_model(samples[:, :12])
        updated = incremental_pca_update(
            old, samples[:, 12:], TrackerConfig(max_components=2, forgetting_factor=1)
        )
        reference = batch_model(samples)
        expected = reference.basis[:, :2] * reference.singular_values[:2]
        self.assertEqual(updated.basis.shape, (7, 2))
        np.testing.assert_allclose(updated.singular_values, reference.singular_values[:2], atol=1e-11)
        np.testing.assert_allclose(scatter(updated), expected @ expected.T, atol=1e-10)
        self.assert_orthonormal(updated)

    def test_repeated_truncated_updates_preserve_basis_and_rank_limit(self):
        model = initialize_appearance(self.rng.normal(size=(4, 5)))
        config = TrackerConfig(max_components=3, forgetting_factor=.95)
        for _ in range(100):
            model = incremental_pca_update(model, self.rng.normal(size=(20, 5)), config)
            self.assertLessEqual(model.basis.shape[1], 3)
            self.assert_orthonormal(model)

    def test_update_preserves_inputs(self):
        old = batch_model(self.rng.normal(size=(4, 9)))
        samples = self.rng.normal(size=(4, 3))
        before = [old.mean.copy(), old.basis.copy(), old.singular_values.copy(), samples.copy()]
        old_count = old.effective_count
        incremental_pca_update(old, samples, TrackerConfig())
        for expected, actual in zip(before, [old.mean, old.basis, old.singular_values, samples]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(old.effective_count, old_count)

    def test_invalid_samples_and_models_raise_clear_errors(self):
        model = initialize_appearance(np.ones((2, 2)))
        for samples in [np.empty((4, 0)), np.ones((3, 2)), np.ones(4), np.full((4, 1), np.nan)]:
            with self.subTest(shape=samples.shape):
                with self.assertRaises(ValueError):
                    build_mean_corrected_batch(model, samples, 1)
        for f in [-.1, 1.1, np.nan]:
            with self.subTest(forgetting_factor=f):
                with self.assertRaises(ValueError):
                    build_mean_corrected_batch(model, np.ones((4, 1)), f)
        for patch in [np.empty((0, 0)), np.array([[np.inf]])]:
            with self.assertRaises(ValueError):
                initialize_appearance(patch)


if __name__ == "__main__":
    unittest.main()
