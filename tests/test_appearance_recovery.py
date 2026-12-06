"""Appearance memory and loss/recovery regression tests for the notebook."""

from dataclasses import replace
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


def load_tracker():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ivt_tracker
    return vars(ivt_tracker)


API = load_tracker()
TrackerConfig, RecoveryConfig = API['TrackerConfig'], API['RecoveryConfig']
AppearanceModel = API['AppearanceModel']


class AppearanceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.texture = self.rng.integers(70, 200, size=(16, 20), dtype=np.uint8)
        self.frame = np.zeros((72, 96), np.uint8)
        self.frame[20:36, 15:35] = self.texture
        self.gray = self.frame.astype(float) / 255
        self.bbox = (14.5, 19.5, 20., 16.)
        settings = RecoveryConfig(global_after=2, search_interval=1, candidate_budget=400, warmup_frames=2)
        self.config = TrackerConfig(
            patch_shape=(16, 20), num_particles=12, batch_size=2,
            max_components=3, motion_std=(0.,) * 6, enable_recovery=True, recovery=settings,
        )
        self.tracker = API['initialize_tracker'](self.gray, self.bbox, self.config)

    def test_memory_preserves_anchors_bounds_recent_window_and_copies_arrays(self):
        config = replace(self.config, recovery=replace(self.config.recovery, anchor_count=2, recent_count=2))
        tracker = API['initialize_tracker'](self.gray, self.bbox, config)
        first_mean = tracker.memory[0].appearance.mean.copy()
        first_state = tracker.memory[0].reference_state.copy()
        for index in range(1, 7):
            tracker.appearance.mean[:] += .001
            tracker.last_reliable_state[0] += .1
            API['remember_appearance'](tracker, index, config, tracker.appearance.mean.reshape(config.patch_shape))
        self.assertEqual([s.checkpoint_id for s in tracker.memory], [0, 1, 5, 6])
        self.assertEqual([s.is_anchor for s in tracker.memory], [True, True, False, False])
        np.testing.assert_array_equal(tracker.memory[0].appearance.mean, first_mean)
        np.testing.assert_array_equal(tracker.memory[0].reference_state, first_state)
        for snapshot in tracker.memory:
            self.assertFalse(np.shares_memory(snapshot.appearance.mean, tracker.appearance.mean))
            self.assertFalse(np.shares_memory(snapshot.reference_state, tracker.last_reliable_state))

    def test_spatial_information_rejects_flat_one_direction_and_noisy_crops(self):
        reference = self.tracker.initial_information
        self.assertTrue(API['information_is_sufficient'](reference, reference, self.config))
        crops = {
            'flat': np.full(self.config.patch_shape, .5),
            'one direction': np.tile(np.linspace(.2, .8, 20), (16, 1)),
            'small pixel noise': .5 + self.rng.normal(0., .005, self.config.patch_shape),
        }
        for name, crop in crops.items():
            with self.subTest(crop=name):
                information = API['patch_information'](crop)
                self.assertFalse(API['information_is_sufficient'](information, reference, self.config))
        original = API['patch_information'](self.texture / 255.)
        rotated = API['patch_information'](np.rot90(self.texture / 255.))
        self.assertAlmostEqual(original.min_gradient_eigenvalue, rotated.min_gradient_eigenvalue)

    def test_information_uses_initial_relative_thresholds_as_well_as_absolute_floors(self):
        reference = self.tracker.initial_information
        crop = self.texture / 255.
        crop = .5 + .4 * (crop - crop.mean())
        information = API['patch_information'](crop)
        self.assertGreater(information.standard_deviation, self.config.recovery.min_patch_std)
        self.assertGreater(information.min_gradient_eigenvalue, self.config.recovery.min_texture_eigenvalue)
        self.assertFalse(API['information_is_sufficient'](information, reference, self.config))
        relaxed = replace(self.config, recovery=replace(self.config.recovery, min_texture_ratio=.10))
        self.assertTrue(API['information_is_sufficient'](information, reference, relaxed))
        flat = API['patch_information'](np.full(self.config.patch_shape, .5))
        self.assertFalse(API['information_is_sufficient'](flat, flat, relaxed))

    def test_rejecting_a_weak_current_crop_preserves_existing_window_and_checkpoint_ids(self):
        config = replace(self.config, recovery=replace(self.config.recovery, anchor_count=1, recent_count=1))
        tracker = API['initialize_tracker'](self.gray, self.bbox, config)
        patch = tracker.appearance.mean.reshape(config.patch_shape)
        self.assertTrue(API['remember_appearance'](tracker, 1, config, patch))
        saved = list(tracker.memory)
        next_id = tracker.next_snapshot_id
        rejected = API['remember_appearance'](tracker, 2, config, np.full(config.patch_shape, patch.mean()))
        self.assertFalse(rejected)  # The model mean still has texture; the current crop does not.
        self.assertEqual([s.checkpoint_id for s in tracker.memory], [0, 1])
        self.assertTrue(all(a is b for a, b in zip(tracker.memory, saved)))
        self.assertEqual(tracker.next_snapshot_id, next_id)

    def test_rejects_a_weak_model_mean_even_when_the_current_crop_has_texture(self):
        patch = self.tracker.appearance.mean.reshape(self.config.patch_shape).copy()
        self.tracker.appearance.mean[:] = patch.mean()
        self.assertFalse(API['remember_appearance'](self.tracker, 1, self.config, patch))
        self.assertEqual([s.checkpoint_id for s in self.tracker.memory], [0])

    def test_search_excludes_weak_saved_means_and_crop_metadata_before_normalizing_priors(self):
        tracker = self.tracker
        sample = tracker.appearance.mean[:, None].copy()
        expected = API['match_appearance_memory'](sample, tracker, self.config)
        snapshot = tracker.memory[0]
        flat = np.full(self.config.patch_shape, sample.mean())
        tracker.memory.extend([
            replace(snapshot, checkpoint_id=98, appearance=API['initialize_appearance'](flat)),
            replace(snapshot, checkpoint_id=99, crop_information=API['patch_information'](flat)),
            replace(snapshot, checkpoint_id=100, crop_information=None),
        ])
        usable = API['usable_appearance_snapshots'](tracker, self.config)
        self.assertEqual([s.checkpoint_id for s in usable], [0])
        actual = API['match_appearance_memory'](sample, tracker, self.config)
        for before, after in zip(expected, actual):
            np.testing.assert_allclose(before, after)
        scores, confidence, ids = API['match_appearance_memory'](flat.reshape(-1, 1), tracker, self.config)
        self.assertTrue(np.isneginf(scores[0]))
        self.assertEqual(confidence[0], 0.)
        self.assertEqual(ids[0], -1)
        import cv2
        with patch.object(cv2, 'matchTemplate', wraps=cv2.matchTemplate) as matching:
            API['coarse_memory_candidates'](self.gray, tracker, self.config)
        self.assertEqual(matching.call_count, 2 * len(self.config.recovery.scale_factors))

    def test_rich_stationary_target_retains_checkpoints_despite_zero_temporal_pca_rank(self):
        for index in range(1, self.config.batch_size + 1):
            API['track_frame'](self.gray, self.tracker, index, self.config, self.rng)
        self.assertEqual(self.tracker.appearance.basis.shape[1], 0)
        self.assertGreater(len(self.tracker.memory), 1)
        self.assertTrue(all(s.crop_information is not None for s in self.tracker.memory))

    def test_no_informative_reference_cannot_confirm_a_flat_background(self):
        frame = np.full_like(self.gray, .5)
        tracker = API['initialize_tracker'](frame, self.bbox, self.config)
        self.assertEqual(tracker.memory, [])
        state = tracker.estimate.copy()
        with patch.dict(API, {
            'recovery_candidates': lambda *args: (state[None, :].copy(), 1.),
            'coarse_memory_candidates': lambda *args: np.empty((0, 6)),
        }):
            for index in range(self.config.recovery.confirm_frames + 1):
                result = API['recover_tracker'](frame, tracker, index, self.config)
                self.assertEqual(result.status, 'lost')
                self.assertEqual(tracker.confirmation_hits, 0)

    def test_full_gaussian_scores_match_dense_covariance_for_different_ranks(self):
        samples = self.rng.normal(size=(5, 7))
        config = TrackerConfig(noise_variance=.1)
        for rank in [0, 2, 5]:
            with self.subTest(rank=rank):
                basis, _ = np.linalg.qr(self.rng.normal(size=(5, rank)), mode='reduced')
                values = np.arange(rank, 0, -1, dtype=float)
                model = AppearanceModel(self.rng.normal(size=5), basis, values, 4.)
                diagonal = np.maximum(values**2 / 4, .1)
                covariance = .1 * (np.eye(5) - basis @ basis.T) + (basis * diagonal) @ basis.T
                sign, logdet = np.linalg.slogdet(covariance)
                self.assertEqual(sign, 1)
                expected = []
                for sample in samples.T:
                    z = sample - model.mean
                    expected.append(-.5 * (z @ np.linalg.solve(covariance, z) + logdet + 5 * np.log(2 * np.pi)))
                actual, _ = API['gaussian_memory_log_likelihood'](samples, model, config)
                np.testing.assert_allclose(actual, expected, atol=1e-11)

    def test_determinant_prevents_a_broad_model_winning_just_by_lower_error(self):
        config = TrackerConfig(noise_variance=1.)
        narrow = AppearanceModel(np.zeros(2), np.empty((2, 0)), np.empty(0), 1.)
        broad = AppearanceModel(np.zeros(2), np.eye(2), np.array([10., 10.]), 1.)
        samples = np.full((2, 1), .1)
        narrow_score, narrow_error = API['gaussian_memory_log_likelihood'](samples, narrow, config)
        broad_score, broad_error = API['gaussian_memory_log_likelihood'](samples, broad, config)
        self.assertLess(broad_error[0], narrow_error[0])
        self.assertGreater(narrow_score[0], broad_score[0])

    def test_anchor_prior_and_matching_one_appropriate_snapshot(self):
        config = replace(self.config, recovery=replace(self.config.recovery, anchor_count=1))
        tracker = API['initialize_tracker'](self.gray, self.bbox, config)
        API['remember_appearance'](tracker, 1, config, tracker.appearance.mean.reshape(config.patch_shape))
        samples = tracker.memory[0].appearance.mean[:, None]
        _, confidence, ids = API['match_appearance_memory'](samples, tracker, config)
        self.assertEqual(ids[0], 0)
        self.assertAlmostEqual(confidence[0], 1.)
        tracker.appearance.mean += .2
        API['remember_appearance'](tracker, 2, config, tracker.appearance.mean.reshape(config.patch_shape))
        scores, confidence, ids = API['match_appearance_memory'](tracker.appearance.mean[:, None], tracker, config)
        self.assertTrue(np.isfinite(scores[0]))
        self.assertEqual(ids[0], 2)  # A recent appearance can beat permanent anchors.
        self.assertAlmostEqual(confidence[0], 1.)

    def test_flat_crops_cannot_match_a_textured_reference(self):
        samples = np.full((320, 1), self.tracker.appearance.mean.mean())
        scores, confidence, ids = API['match_appearance_memory'](samples, self.tracker, self.config)
        self.assertTrue(np.isneginf(scores[0]))
        self.assertEqual(confidence[0], 0)
        self.assertEqual(ids[0], -1)

    def test_broad_textured_pca_model_cannot_accept_a_high_contrast_single_direction_crop(self):
        tracker = self.tracker
        mean = tracker.appearance.mean.copy()
        ramp = np.tile(np.linspace(.2, .8, 20), (16, 1))
        direction = ramp.ravel() - mean
        basis = direction[:, None] / np.linalg.norm(direction)
        model = AppearanceModel(mean, basis, np.array([100.]), 1.)
        tracker.memory[0] = replace(tracker.memory[0], appearance=model)
        self.assertEqual(len(API['usable_appearance_snapshots'](tracker, self.config)), 1)
        self.assertGreater(ramp.std(), self.config.recovery.min_contrast_ratio * mean.std())
        _, error = API['gaussian_memory_log_likelihood'](ramp.reshape(-1, 1), model, self.config)
        self.assertGreater(np.exp(-.5 * error[0]), self.config.recovery.recovery_confidence)
        scores, confidence, ids = API['match_appearance_memory'](ramp.reshape(-1, 1), tracker, self.config)
        self.assertTrue(np.isneginf(scores[0]))
        self.assertEqual(confidence[0], 0.)
        self.assertEqual(ids[0], -1)
        # This same false match must never accumulate a recovery confirmation.
        frame = np.zeros_like(self.gray)
        frame[20:36, 15:35] = ramp
        state = tracker.estimate.copy()
        with patch.dict(API, {
            'recovery_candidates': lambda *args: (state[None, :].copy(), 1.),
            'coarse_memory_candidates': lambda *args: np.empty((0, 6)),
        }):
            for index in range(self.config.recovery.confirm_frames + 1):
                result = API['recover_tracker'](frame, tracker, index, self.config)
                self.assertEqual(result.status, 'lost')
                self.assertEqual(tracker.confirmation_hits, 0)

    def test_geometry_rejects_points_thin_boxes_and_sudden_jumps(self):
        states = np.repeat(self.tracker.estimate[None, :], 4, axis=0)
        states[1, 3] = 1e-6
        states[2, 4] = 1e-6
        states[3, 0] += 200
        valid = API['reliable_geometry'](states, self.tracker, self.config)
        np.testing.assert_array_equal(valid, [True, False, False, False])

    def test_recovery_search_uses_saved_sizes_even_if_live_box_collapsed(self):
        self.tracker.estimate[3:5] = 1e-6
        self.tracker.lost_frames = 10
        states, _ = API['recovery_candidates'](self.gray.shape, self.tracker, self.config)
        self.assertGreater(len(states), 0)
        self.assertTrue(API['reliable_geometry'](states, self.tracker, self.config, check_step=False).all())
        self.assertGreaterEqual(states[:, 3].min(), 15.)
        self.assertTrue(np.all(states[:, 4] == .8))

    def test_loss_freezes_model_and_memory_and_discards_queued_training(self):
        tracker = self.tracker
        model = tracker.appearance
        saved = API['copy_appearance'](model)
        tracker.pending_patches.append(np.zeros(320))
        # Force a size collapse; disappearance/confidence alone no longer enters recovery.
        tracker.particles[:, 3] *= .5
        for index in range(1, 4):
            result = API['track_frame'](np.zeros_like(self.gray), tracker, index, self.config, self.rng)
            self.assertEqual(result.status, 'lost')
            self.assertIs(tracker.appearance, model)
            self.assertEqual(len(tracker.memory), 1)
            self.assertEqual(tracker.pending_patches, [])
            np.testing.assert_allclose(result.estimate, tracker.last_reliable_state)
        np.testing.assert_array_equal(model.mean, saved.mean)
        np.testing.assert_array_equal(model.basis, saved.basis)
        np.testing.assert_array_equal(model.singular_values, saved.singular_values)
        self.assertEqual(model.effective_count, saved.effective_count)

    def test_all_invalid_normal_particles_hold_previous_box_without_entering_recovery(self):
        invalid = np.repeat(self.tracker.estimate[None, :], self.config.num_particles, axis=0)
        invalid[:, :2] = -1000
        previous = self.tracker.estimate.copy()
        model = self.tracker.appearance
        with patch.dict(API, {'sample_particles': lambda *args: invalid.copy()}):
            result = API['track_frame'](np.zeros_like(self.gray), self.tracker, 1, self.config, self.rng)
        self.assertEqual(result.status, 'tracking')
        self.assertEqual(self.tracker.mode, 'tracking')
        np.testing.assert_array_equal(result.estimate, previous)
        self.assertIs(self.tracker.appearance, model)
        self.assertEqual(self.tracker.pending_patches, [])

    def test_low_confidence_at_normal_size_keeps_tracking_and_updating_pca(self):
        initial_count = self.tracker.appearance.effective_count
        for index in range(1, self.config.batch_size + 1):
            result = API['track_frame'](np.zeros_like(self.gray), self.tracker, index, self.config, self.rng)
            self.assertLess(result.confidence, self.config.recovery.tracking_confidence)
            self.assertEqual(result.status, 'tracking')
            self.assertEqual(self.tracker.mode, 'tracking')
        self.assertGreater(self.tracker.appearance.effective_count, initial_count)
        self.assertEqual(len(self.tracker.memory), 1)  # Low-confidence updates are not saved as checkpoints.

    def test_small_best_box_enters_recovery_even_when_appearance_confidence_is_high(self):
        # A uniform image matches equally well at the original and collapsed sizes.
        frame = np.full_like(self.gray, .5)
        self.tracker = API['initialize_tracker'](frame, self.bbox, self.config)
        self.tracker.particles[:, 3] *= .5  # Area is 25% of the initial crop.
        patch = API['warp_patch'](frame, self.tracker.particles[0], self.config.patch_shape)
        # The Gaussian fit is perfect, although the new quality gate excludes flat references.
        _, error = API['gaussian_memory_log_likelihood'](
            patch.reshape(-1, 1), self.tracker.appearance, self.config)
        self.assertAlmostEqual(float(np.exp(-.5 * error[0])), 1.)
        model = self.tracker.appearance
        API['track_frame'](frame, self.tracker, 1, self.config, self.rng)
        self.assertEqual(self.tracker.mode, 'recovery')
        self.assertIs(self.tracker.appearance, model)
        self.assertEqual(self.tracker.pending_patches, [])

    def test_a_small_nonwinning_particle_does_not_trigger_recovery(self):
        proposals = np.repeat(self.tracker.estimate[None, :], self.config.num_particles, axis=0)
        proposals[-1, 3] *= .1
        with patch.dict(API, {'sample_particles': lambda *args: proposals.copy()}):
            result = API['track_frame'](self.gray, self.tracker, 1, self.config, self.rng)
        self.assertEqual(result.status, 'tracking')
        self.assertEqual(self.tracker.mode, 'tracking')
        np.testing.assert_array_equal(result.estimate, self.tracker.initial_state)

    def test_equal_peaks_at_distinct_locations_do_not_confirm_recovery(self):
        frame = self.gray.copy()
        frame[35:51, 50:70] = self.texture / 255.
        second = self.tracker.estimate.copy()
        second[:2] = [59.5, 42.5]
        states = np.vstack((self.tracker.estimate, second))
        with patch.dict(API, {'recovery_candidates': lambda *args: (states.copy(), 1.)}):
            for index in range(1, 4):
                result = API['recover_tracker'](frame, self.tracker, index, self.config)
                self.assertEqual(result.status, 'lost')
                self.assertEqual(self.tracker.confirmation_hits, 0)

    def test_one_good_frame_is_not_enough_and_a_miss_resets_confirmation(self):
        state = self.tracker.estimate.copy()
        with patch.dict(API, {'recovery_candidates': lambda *args: (state[None, :].copy(), 1.)}):
            first = API['recover_tracker'](self.gray, self.tracker, 1, self.config)
            self.assertEqual(first.status, 'recovering')
            second = API['recover_tracker'](np.zeros_like(self.gray), self.tracker, 2, self.config)
            self.assertEqual(second.status, 'lost')
            self.assertEqual(self.tracker.confirmation_hits, 0)
            third = API['recover_tracker'](self.gray, self.tracker, 3, self.config)
            self.assertEqual(third.status, 'recovering')
            self.assertEqual(self.tracker.confirmation_hits, 1)

    def confirmation_sequence(self, confidences):
        """Control match quality while exercising the temporal handoff logic."""
        state = self.tracker.estimate.copy()
        current = [0.]

        def evaluate(_frame, states, _tracker, _config):
            return (np.zeros(len(states)), np.full(len(states), current[0]),
                    np.zeros(len(states), dtype=int))

        results = []
        with patch.dict(API, {
            'recovery_candidates': lambda *args: (state[None, :].copy(), 1.),
            'coarse_memory_candidates': lambda *args: np.empty((0, 6)),
            'evaluate_recovery_candidates': evaluate,
        }):
            for index, confidence in enumerate(confidences, start=1):
                current[0] = confidence
                results.append(API['recover_tracker'](self.gray, self.tracker, index, self.config))
        return results

    def test_confirmation_tolerates_a_small_dip_when_window_average_is_high(self):
        confidences = [.78, .77, .72]
        results = self.confirmation_sequence(confidences)
        self.assertEqual([r.status for r in results], ['recovering', 'recovering', 'recovered'])
        self.assertAlmostEqual(results[-1].confidence, np.mean(confidences))
        self.assertEqual(self.tracker.mode, 'tracking')
        self.assertEqual(self.tracker.confirmation_confidences, [])

    def test_confirmation_requires_high_average_over_the_sliding_window(self):
        results = self.confirmation_sequence([.76, .69, .69, .79, .80])
        self.assertEqual([r.status for r in results], ['recovering'] * 4 + ['recovered'])
        self.assertAlmostEqual(results[-1].confidence, np.mean([.69, .79, .80]))

    def test_handoff_restores_full_matched_pca_state_at_new_location_then_resumes_learning(self):
        tracker = self.tracker
        tracker.appearance = AppearanceModel(
            tracker.appearance.mean.copy(), np.ones((320, 1)) / np.sqrt(320), np.array([10.]), 10.,
        )
        API['remember_appearance'](tracker, 2, self.config,
                                   tracker.appearance.mean.reshape(self.config.patch_shape))
        checkpoint = tracker.memory[-1]
        tracker.appearance = API['initialize_appearance'](np.zeros((16, 20)))
        new_state = tracker.initial_state.copy()
        new_state[:2] = [59.5, 42.5]
        new_frame = np.zeros_like(self.gray)
        new_frame[35:51, 50:70] = self.texture / 255. + .15
        with patch.dict(API, {'recovery_candidates': lambda *args: (new_state[None, :].copy(), 1.)}):
            results = [API['recover_tracker'](new_frame, tracker, i, self.config) for i in range(3, 6)]
        self.assertEqual([r.status for r in results], ['recovering', 'recovering', 'recovered'])
        self.assertEqual(results[-1].matched_snapshot_id, checkpoint.checkpoint_id)
        np.testing.assert_allclose(tracker.estimate[:2], [59.5, 42.5], atol=.5)
        for name in ['mean', 'basis', 'singular_values']:
            np.testing.assert_array_equal(getattr(tracker.appearance, name), getattr(checkpoint.appearance, name))
            self.assertFalse(np.shares_memory(getattr(tracker.appearance, name), getattr(checkpoint.appearance, name)))
        self.assertEqual(tracker.appearance.effective_count, 10.)
        self.assertEqual(tracker.mode, 'tracking')
        self.assertEqual(tracker.pending_patches, [])
        np.testing.assert_allclose(tracker.weights, 1 / self.config.num_particles)
        for i in range(self.config.recovery.warmup_frames):
            API['track_frame'](new_frame, tracker, 6 + i, self.config, self.rng)
            self.assertEqual(tracker.appearance.effective_count, 10.)
        for i in range(self.config.batch_size):
            API['track_frame'](new_frame, tracker, 8 + i, self.config, self.rng)
        self.assertGreater(tracker.appearance.effective_count, 10.)

    def test_end_to_end_disappearance_and_reappearance_at_a_different_position(self):
        frames = []
        for index in range(14):
            frame = np.zeros_like(self.frame)
            if index < 5:
                frame[20:36, 15:35] = self.texture
            elif index >= 8:
                frame[35:51, 50:70] = self.texture
            frames.append(frame)
        original_sample = API['sample_particles']
        sample_calls = 0

        def sample_with_collapse(*args):
            nonlocal sample_calls
            proposals = original_sample(*args)
            sample_calls += 1
            if sample_calls == 5:
                proposals[:, 3] *= .5
            return proposals

        with patch.dict(API, {'sample_particles': sample_with_collapse}):
            results = list(API['run_tracker'](frames, self.bbox, self.config))
        self.assertTrue(all(r.status == 'lost' for r in results[5:8]))
        self.assertEqual([r.status for r in results[8:11]], ['recovering', 'recovering', 'recovered'])
        self.assertEqual(results[10].matched_snapshot_id, 0)
        np.testing.assert_allclose(results[10].estimate[:2], [59.5, 42.5], atol=.5)
        self.assertTrue(all(r.status == 'tracking' for r in results[11:]))
        for result in results:
            self.assertGreaterEqual(result.estimate[3]**2 * result.estimate[4], 20 * 16 * .35)

    def test_invalid_recovery_settings_raise_errors(self):
        for kwargs in [dict(anchor_count=0), dict(recent_count=-1), dict(confirm_frames=0),
                       dict(candidate_budget=0), dict(scale_factors=(0.,)),
                       dict(tracking_confidence=.9, recovery_confidence=.8), dict(match_margin=-1.),
                       dict(min_patch_std=0.), dict(min_texture_eigenvalue=float('nan')),
                       dict(min_texture_ratio=1.1)]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RecoveryConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
