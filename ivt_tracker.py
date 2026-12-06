"""Incremental visual tracking (Ross et al.): incremental PCA appearance model + particle filter,
with an appearance-memory recovery step for when the target is lost.

Main entry points: initialize_tracker, track_frame, run_tracker. Settings: TrackerConfig, RecoveryConfig.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class RecoveryConfig:
    anchor_count: int = 3
    recent_count: int = 6
    anchor_weight: float = 2.0
    min_extent_pixels: float = 4.0
    min_area_ratio: float = 0.35  # Enter recovery below this fraction of the initial area.
    max_step_ratio: float = 1.35
    max_jump_ratio: float = 1.5
    tracking_confidence: float = 0.55  # Checkpoint-saving threshold; never triggers recovery.
    recovery_confidence: float = 0.75
    min_contrast_ratio: float = 0.30
    min_patch_std: float = 0.02          # Absolute spatial contrast floor, pixels in [0, 1].
    min_texture_eigenvalue: float = 1e-5 # Absolute floor for the smaller gradient eigenvalue.
    min_texture_ratio: float = 0.20     # Fraction of the initial crop's smaller eigenvalue.
    match_margin: float = 0.02
    confirm_frames: int = 3
    warmup_frames: int = 3
    scale_factors: tuple[float, ...] = (0.75, 0.90, 1.0, 1.15, 1.35)
    local_radius: float = 1.5
    global_after: int = 8
    search_interval: int = 2
    candidate_budget: int = 1200

    def __post_init__(self) -> None:
        for name in ('anchor_count', 'confirm_frames', 'global_after', 'search_interval', 'candidate_budget'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
        for name in ('recent_count', 'warmup_frames'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer.')
        for name in ('anchor_weight', 'min_extent_pixels', 'max_jump_ratio', 'local_radius',
                     'min_patch_std', 'min_texture_eigenvalue'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if not np.isfinite(self.max_step_ratio) or self.max_step_ratio <= 1:
            raise ValueError('max_step_ratio must exceed one.')
        for name in ('min_area_ratio', 'min_contrast_ratio', 'min_texture_ratio',
                     'tracking_confidence', 'recovery_confidence'):
            if not np.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0, 1].')
        if self.recovery_confidence <= self.tracking_confidence:
            raise ValueError('Recovery confidence must exceed the checkpoint-saving threshold.')
        if not np.isfinite(self.match_margin) or self.match_margin < 0:
            raise ValueError('match_margin must be finite and nonnegative.')
        if not self.scale_factors or not np.all(np.isfinite(self.scale_factors)) or min(self.scale_factors) <= 0:
            raise ValueError('Provide positive finite scale_factors.')


@dataclass(frozen=True)
class TrackerConfig:
    # Baseline values from Section 4.
    patch_shape: tuple[int, int] = (32, 32)
    max_components: int = 16
    num_particles: int = 600
    batch_size: int = 5
    forgetting_factor: float = 0.95

    # Example settings: tune for your image scale and sequence.
    motion_std: tuple[float, ...] = (4.0, 4.0, 0.03, 1.0, 0.02, 0.03)
    noise_variance: float = 0.01
    use_robust_loss: bool = True
    robust_sigma: float = 0.1
    seed: int = 0

    enable_recovery: bool = False  # Enabled explicitly in the run configuration.
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)

    def __post_init__(self) -> None:
        if len(self.patch_shape) != 2 or min(self.patch_shape) <= 0:
            raise ValueError("patch_shape must contain two positive dimensions.")
        if min(self.max_components, self.num_particles, self.batch_size) <= 0:
            raise ValueError("Component, particle, and batch counts must be positive.")
        if not 0.0 <= self.forgetting_factor <= 1.0:
            raise ValueError("forgetting_factor must be in [0, 1].")
        if len(self.motion_std) != 6 or not np.all(np.isfinite(self.motion_std)):
            raise ValueError("Provide six finite motion standard deviations.")
        if np.any(np.asarray(self.motion_std) < 0):
            raise ValueError("Motion standard deviations must be nonnegative.")
        if not np.isfinite(self.noise_variance) or self.noise_variance <= 0:
            raise ValueError("noise_variance must be finite and positive.")
        if not np.isfinite(self.robust_sigma) or self.robust_sigma <= 0:
            raise ValueError("robust_sigma must be finite and positive.")
        if not isinstance(self.enable_recovery, (bool, np.bool_)):
            raise ValueError("enable_recovery must be a boolean.")
        if not isinstance(self.recovery, RecoveryConfig):
            raise ValueError("recovery must be a RecoveryConfig instance.")


@dataclass
class AppearanceModel:
    mean: FloatArray                    # (d,)
    basis: FloatArray                   # (d, k), orthonormal columns
    singular_values: FloatArray         # (k,), descending; not eigenvalues
    effective_count: float              # Mean-update history size, not frame index


@dataclass(frozen=True)
class PatchInformation:
    standard_deviation: float
    min_gradient_eigenvalue: float


@dataclass(frozen=True)
class AppearanceSnapshot:
    checkpoint_id: int
    frame_index: int
    appearance: AppearanceModel
    reference_state: FloatArray
    is_anchor: bool
    crop_information: PatchInformation | None = None


@dataclass
class TrackerState:
    particles: FloatArray               # (M, 6); initially M = 1
    weights: FloatArray                 # (M,), sums to one
    estimate: FloatArray                # (6,), maximum-weight state
    appearance: AppearanceModel
    pending_patches: list[FloatArray] = field(default_factory=list)
    memory: list[AppearanceSnapshot] = field(default_factory=list)
    initial_state: FloatArray | None = None
    last_reliable_state: FloatArray | None = None
    initial_information: PatchInformation | None = None
    next_snapshot_id: int = 0
    mode: str = 'tracking'
    lost_frames: int = 0
    confirmation_hits: int = 0
    confirmation_confidences: list[float] = field(default_factory=list)
    candidate_state: FloatArray | None = None
    candidate_snapshot_id: int | None = None
    learning_holdoff: int = 0


@dataclass
class TrackingResult:
    frame_index: int
    estimate: FloatArray                # (6,)
    corners: FloatArray                 # (4, 2), image-space polygon
    best_log_likelihood: float | None    # None for the manually initialized frame
    num_components: int
    status: str = 'tracking'
    confidence: float | None = None
    matched_snapshot_id: int | None = None
    memory_size: int = 0


def iter_video_frames(
    video_path: str | Path, max_frames: int | None = None
) -> Iterator[ImageArray]:
    """Yield uint8 BGR frames. Release the capture when this generator closes."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(video_path)
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {video_path}")
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
            index += 1
    finally:
        capture.release()


def iter_image_frames(
    directory: str | Path, pattern: str = "*.jpg"
) -> Iterator[ImageArray]:
    """Yield uint8 BGR images, sorted lexically; prefer zero-padded filenames."""
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No images match {pattern!r} in {directory}")
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Could not read image: {path}")
        yield frame


def preprocess_frame(frame: ImageArray) -> FloatArray:
    """Convert a uint8 grayscale/BGR frame to a 2D float64 image in [0, 1]."""
    if frame.dtype != np.uint8:
        raise ValueError("Expected uint8 input. Normalize other formats explicitly.")
    if frame.ndim == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim != 2:
        raise ValueError("Expected a grayscale image or a three-channel BGR image.")
    return frame.astype(np.float64) / 255.0


def bbox_to_state(bbox: tuple[float, float, float, float]) -> FloatArray:
    """Convert (left, top, width, height) to the notebook's affine state."""
    x, y, width, height = bbox
    if not np.all(np.isfinite(bbox)) or width <= 0 or height <= 0:
        raise ValueError("The initial bounding box must be finite with positive size.")
    return np.array([
        x + width / 2, y + height / 2, 0.0, width, height / width, 0.0
    ], dtype=np.float64)


def state_to_affine(state: FloatArray) -> FloatArray:
    """Map centered-unit-square coordinates to image coordinates with a 2x3 matrix.

    State order: (cx, cy, theta, scale, aspect, phi), with angles in radians.
    Positive rotation is clockwise when image y increases downward.
    At theta == phi == 0, scale is width and scale * aspect is height.
    """
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("state must contain six finite affine parameters.")
    cx, cy, theta, scale, aspect, phi = state
    if scale <= 0 or aspect <= 0:
        raise ValueError("Scale and aspect ratio must be positive.")

    # Rotation of the whole patch.
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    rotation = np.array([
        [cos_theta, -sin_theta],
        [sin_theta, cos_theta],
    ])

    # Orient the axes along which the aspect-ratio stretch is applied.
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    stretch_axes = np.array([
        [cos_phi, -sin_phi],
        [sin_phi, cos_phi],
    ])
    linear = scale * (
        rotation @ stretch_axes @ np.diag([1.0, aspect]) @ stretch_axes.T
    )

    # [image_x, image_y] = linear @ [u, v] + [cx, cy].
    return np.column_stack((linear, [cx, cy]))


_SMOOTHED = {"frame": None, "levels": {}}


def smoothed_frame(gray_frame: FloatArray, state: FloatArray, patch_shape: tuple[int, int]) -> FloatArray:
    """Blur in proportion to how much the box shrinks to patch_shape (anti-aliasing), cached per frame."""
    factor = np.sqrt(state[3] / patch_shape[1] * state[3] * state[4] / patch_shape[0])
    level = int(np.floor(2 * np.log2(factor))) if factor > 1 else 0  # half-octave steps
    if level == 0:
        return gray_frame
    if _SMOOTHED["frame"] is not gray_frame:
        _SMOOTHED["frame"], _SMOOTHED["levels"] = gray_frame, {}
    if level not in _SMOOTHED["levels"]:
        k = 2 ** (level / 2)
        _SMOOTHED["levels"][level] = cv2.GaussianBlur(gray_frame, (0, 0), 0.5 * np.sqrt(k * k - 1))
    return _SMOOTHED["levels"][level]


def warp_patch(
    gray_frame: FloatArray,
    state: FloatArray,
    patch_shape: tuple[int, int],
) -> FloatArray | None:
    """Sample a rotated/scaled region into a float64 (height, width) patch.

    Output pixel centers span the centered unit square. The affine matrix
    maps those centers to source-image coordinates for bilinear sampling.
    Return None for a nonfinite/nonpositive candidate or if any sample falls
    outside the image's pixel-center bounds. Malformed shapes raise ValueError.
    """
    gray_frame = np.asarray(gray_frame, dtype=np.float64)
    if gray_frame.ndim != 2 or gray_frame.size == 0:
        raise ValueError("gray_frame must be a nonempty 2D grayscale image.")
    if len(patch_shape) != 2 or any(
        not isinstance(size, (int, np.integer)) or size <= 0
        for size in patch_shape
    ):
        raise ValueError("patch_shape must contain two positive integers.")

    state = np.asarray(state, dtype=np.float64)
    if state.shape != (6,):
        raise ValueError("state must have shape (6,).")
    if not np.all(np.isfinite(state)) or state[3] <= 0 or state[4] <= 0:
        return None

    height, width = patch_shape
    u = (np.arange(width, dtype=np.float64) + 0.5) / width - 0.5
    v = (np.arange(height, dtype=np.float64) + 0.5) / height - 0.5
    grid_u, grid_v = np.meshgrid(u, v)
    matrix = state_to_affine(state)

    # Each entry gives the source location for one output pixel.
    map_x = matrix[0, 0] * grid_u + matrix[0, 1] * grid_v + matrix[0, 2]
    map_y = matrix[1, 0] * grid_u + matrix[1, 1] * grid_v + matrix[1, 2]
    image_height, image_width = gray_frame.shape
    if (
        not np.all(np.isfinite(map_x))
        or not np.all(np.isfinite(map_y))
        or np.any(map_x < 0)
        or np.any(map_x > image_width - 1)
        or np.any(map_y < 0)
        or np.any(map_y > image_height - 1)
    ):
        return None

    # remap expects float32 coordinate maps. Source/output pixels stay float64.
    # Edge replication protects interpolation at valid boundary coordinates;
    # out-of-image sampling points have already been rejected above.
    return cv2.remap(
        smoothed_frame(gray_frame, state, patch_shape),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def state_to_corners(state: FloatArray) -> FloatArray:
    """Return four image-space corners, shape (4, 2), for plotting the patch.

    Order follows the canonical square: top-left, top-right, bottom-right,
    bottom-left. After rotation, these labels refer to the original square.
    """
    canonical_corners = np.array([
        [-0.5, -0.5], [0.5, -0.5],
        [0.5, 0.5], [-0.5, 0.5],
    ], dtype=np.float64)
    matrix = state_to_affine(state)
    return canonical_corners @ matrix[:, :2].T + matrix[:, 2]


def initialize_appearance(patch: FloatArray) -> AppearanceModel:
    """Initialize the mean from one patch, with an empty basis (Figure 3)."""
    patch = np.asarray(patch, dtype=np.float64)
    if patch.size == 0 or not np.all(np.isfinite(patch)):
        raise ValueError("The initial patch must be nonempty and finite.")
    vector = patch.ravel(order="C").copy()
    return AppearanceModel(
        mean=vector,
        basis=np.empty((vector.size, 0), dtype=np.float64),
        singular_values=np.empty(0, dtype=np.float64),
        effective_count=1.0,
    )


def build_mean_corrected_batch(
    model: AppearanceModel,
    new_samples: FloatArray,
    forgetting_factor: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Return (B_hat, updated_mean, updated_effective_count).

    new_samples has shape (d, m), with m >= 1 uncentered patch columns.
    B_hat has shape (d, m + 1): m batch-centered observations followed by
    the mean-correction vector. The input model and samples are preserved.
    """
    old_mean = np.asarray(model.mean, dtype=np.float64)
    samples = np.asarray(new_samples, dtype=np.float64)
    if old_mean.ndim != 1 or old_mean.size == 0 or not np.all(np.isfinite(old_mean)):
        raise ValueError("The model mean must be a nonempty finite vector.")
    if samples.ndim != 2 or samples.shape[0] != old_mean.size or samples.shape[1] == 0:
        raise ValueError("new_samples must have shape (d, m), with m >= 1.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("new_samples must contain only finite values.")
    if not np.isfinite(forgetting_factor) or not 0 <= forgetting_factor <= 1:
        raise ValueError("forgetting_factor must be finite and in [0, 1].")
    if not np.isfinite(model.effective_count) or model.effective_count <= 0:
        raise ValueError("The effective sample count must be finite and positive.")

    # Decay the history used for the mean, then merge the old and new means.
    m = samples.shape[1]
    old_count = forgetting_factor * model.effective_count
    updated_count = old_count + m
    batch_mean = samples.mean(axis=1)
    old_weight = old_count / updated_count
    updated_mean = old_weight * old_mean + (m / updated_count) * batch_mean

    # The extra vector accounts for the shift between the two batch means.
    centered_batch = samples - batch_mean[:, None]
    correction = np.sqrt(old_weight * m) * (batch_mean - old_mean)
    B_hat = np.column_stack((centered_batch, correction))
    return B_hat, updated_mean, float(updated_count)


def incremental_pca_update(
    model: AppearanceModel,
    new_samples: FloatArray,
    config: TrackerConfig,
) -> AppearanceModel:
    """Update PCA using Figure 1, retaining at most max_components directions.

    Apply f to old singular values and f to the mean's effective count, as
    described in Section 3.1.1. Empty bases and rank-deficient batches are
    supported. Return a new model without retaining historical observations.
    """
    B_hat, updated_mean, updated_count = build_mean_corrected_batch(
        model, new_samples, config.forgetting_factor
    )
    dimension = B_hat.shape[0]
    U = np.asarray(model.basis, dtype=np.float64)
    singular_values = np.asarray(model.singular_values, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] != dimension or U.shape[1] > dimension:
        raise ValueError("The model basis must have shape (d, k), with k <= d.")
    if singular_values.shape != (U.shape[1],):
        raise ValueError("Provide one singular value per basis column.")
    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(singular_values)):
        raise ValueError("The basis and singular values must be finite.")
    if np.any(singular_values < 0):
        raise ValueError("Singular values must be nonnegative.")
    if not np.allclose(U.T @ U, np.eye(U.shape[1]), rtol=1e-8, atol=1e-10):
        raise ValueError("The model basis must have orthonormal columns.")

    f = config.forgetting_factor
    if f == 0:
        # A complete reset must depend only on the new batch.
        U = np.empty((dimension, 0), dtype=np.float64)
        singular_values = np.empty(0, dtype=np.float64)
    old_values = f * singular_values
    k = U.shape[1]

    # Figure 1, step 3: B_tilde = orth(B_hat - U @ U.T @ B_hat).
    P = U.T @ B_hat
    E = B_hat - U @ P
    # Remove numerical leakage into U while preserving B_hat = U @ P + E.
    leakage = U.T @ E
    P = P + leakage
    E = E - U @ leakage
    scale = max(
        float(np.linalg.norm(B_hat)),
        float(np.linalg.norm(updated_mean)),
        float(np.max(old_values, initial=0.0)),
    )
    tolerance = np.finfo(np.float64).eps * max(dimension, k + B_hat.shape[1]) * scale
    # A thin SVD implements orth(E); keep only significant new directions.
    residual_basis, residual_values, _ = np.linalg.svd(E, full_matrices=False)
    rank = min(int(np.count_nonzero(residual_values > tolerance)), dimension - k)
    B_tilde = residual_basis[:, :rank]

    # Construct R directly, without QR of [f*U*S, B_hat] or [U, B_tilde].
    # R = [[f*S, U.T @ B_hat], [0, B_tilde.T @ E]].
    R = np.zeros((k + rank, k + B_hat.shape[1]), dtype=np.float64)
    R[:k, :k] = np.diag(old_values)
    R[:k, k:] = P
    R[k:, k:] = B_tilde.T @ E
    expanded_basis = np.column_stack((U, B_tilde))
    if expanded_basis.shape[1] == 0:
        return AppearanceModel(
            mean=updated_mean,
            basis=expanded_basis,
            singular_values=np.empty(0, dtype=np.float64),
            effective_count=updated_count,
        )

    # Figure 1, steps 4-5: this SVD computes the updated principal components.
    rotation, updated_values, _ = np.linalg.svd(R, full_matrices=False)
    keep = min(config.max_components, int(np.count_nonzero(updated_values > tolerance)))
    updated_basis = expanded_basis @ rotation[:, :keep]
    return AppearanceModel(
        mean=updated_mean,
        basis=updated_basis,
        singular_values=updated_values[:keep].copy(),
        effective_count=updated_count,
    )


def project_appearance(
    samples: FloatArray, model: AppearanceModel
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return coefficients (k, N), reconstructions (d, N), residuals (d, N)."""
    centered = samples - model.mean[:, None]
    coefficients = model.basis.T @ centered
    reconstructions = model.mean[:, None] + model.basis @ coefficients
    residuals = samples - reconstructions
    return coefficients, reconstructions, residuals


def robust_penalty(residuals: FloatArray, sigma: float) -> FloatArray:
    """Elementwise robust penalty from Section 3.2.2; sigma must be positive."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive.")
    squared = np.square(residuals)
    return squared / (sigma**2 + squared)


def appearance_log_likelihood(
    samples: FloatArray,
    model: AppearanceModel,
    config: TrackerConfig,
) -> FloatArray:
    """Return unnormalized log scores (N,) for patch columns of shape (d, N).

    Non-robust mode uses Equation 13, omitting terms shared by all candidates.
    D_diag contains covariance eigenvalues estimated as s**2 / effective_count
    and floored at noise_variance; no dense covariance or inverse is formed.

    Robust mode replaces each squared residual/coefficient t**2 with
    robust_sigma**2 * rho(t, robust_sigma). This implementation choice agrees
    with squared error near zero and bounds the contribution of large errors.
    Scores in this mode are robust particle scores, not normalized Gaussian
    log densities. An empty basis reduces to comparison with the mean patch.
    """
    samples = np.asarray(samples, dtype=np.float64)
    mean = model.mean
    basis = model.basis
    singular_values = model.singular_values
    if mean.ndim != 1 or mean.size == 0 or not np.all(np.isfinite(mean)):
        raise ValueError("The model mean must be a nonempty finite vector.")
    if samples.ndim != 2 or samples.shape[0] != mean.size:
        raise ValueError("samples must have shape (d, N), one patch per column.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples must contain only finite values.")
    if basis.ndim != 2 or basis.shape[0] != mean.size or basis.shape[1] > mean.size:
        raise ValueError("The model basis must have shape (d, k), with k <= d.")
    if singular_values.shape != (basis.shape[1],):
        raise ValueError("Provide one singular value per basis column.")
    if not np.all(np.isfinite(basis)) or not np.all(np.isfinite(singular_values)):
        raise ValueError("The basis and singular values must be finite.")
    if np.any(singular_values < 0):
        raise ValueError("Singular values must be nonnegative.")
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), rtol=1e-8, atol=1e-10):
        raise ValueError("The model basis must have orthonormal columns.")
    if not np.isfinite(model.effective_count) or model.effective_count <= 0:
        raise ValueError("The effective sample count must be finite and positive.")

    # a: (k, N), r: (d, N). Reconstruction is not needed for scoring.
    coefficients, _, residuals = project_appearance(samples, model)
    D_diag = np.maximum(
        singular_values**2 / max(model.effective_count, 1.0),
        config.noise_variance,
    )  # (k,), storing only the diagonal entries of D.

    if config.use_robust_loss:
        sigma = config.robust_sigma
        residual_costs = sigma**2 * robust_penalty(residuals, sigma)
        coefficient_costs = sigma**2 * robust_penalty(coefficients, sigma)
    else:
        residual_costs = residuals**2
        coefficient_costs = coefficients**2

    # Sum over pixels/basis directions, keeping one score per candidate.
    distance_to = np.sum(residual_costs, axis=0) / config.noise_variance
    distance_within = np.sum(coefficient_costs / D_diag[:, None], axis=0)
    # When k == 0, the empty within-subspace sum is zero for every candidate.
    return -0.5 * (distance_to + distance_within)


def normalize_log_weights(log_weights: FloatArray) -> FloatArray:
    """Normalize log scores stably; -inf marks an invalid candidate."""
    log_weights = np.asarray(log_weights, dtype=np.float64)
    if log_weights.ndim != 1 or log_weights.size == 0:
        raise ValueError("Expected a nonempty vector of log weights.")
    if np.any(np.isnan(log_weights)) or np.any(np.isposinf(log_weights)):
        raise ValueError("Log weights must be finite or negative infinity.")
    finite = np.isfinite(log_weights)
    if not finite.any():
        raise RuntimeError(
            "Every particle is invalid. Check initialization, warping, and motion settings."
        )
    weights = np.zeros_like(log_weights)
    weights[finite] = np.exp(log_weights[finite] - log_weights[finite].max())
    return weights / weights.sum()


def systematic_resample(
    weights: FloatArray,
    num_samples: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Return num_samples parent indices from a nonnegative weight vector.

    Weights may be unnormalized, but must be finite and have positive mass.
    Use one random offset followed by equally spaced positions on the CDF.
    The input population size M may differ from num_samples; in particular,
    a single initial particle can produce the entire next population.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("weights must be a nonempty vector.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Weights must be finite and nonnegative.")
    if (
        isinstance(num_samples, (bool, np.bool_))
        or not isinstance(num_samples, (int, np.integer))
        or num_samples <= 0
    ):
        raise ValueError("num_samples must be a positive integer.")
    largest_weight = weights.max()
    if largest_weight == 0:
        raise ValueError("At least one weight must be positive.")

    # Scaling by the maximum avoids overflow for unnormalized finite weights.
    cumulative = np.cumsum(weights / largest_weight)
    cumulative /= cumulative[-1]
    cumulative[-1] = 1.0
    positions = (rng.random() + np.arange(num_samples, dtype=np.float64)) / num_samples
    positions = np.minimum(positions, np.nextafter(1.0, 0.0))
    # side='right' skips zero-weight intervals, including when the offset is zero.
    return np.searchsorted(cumulative, positions, side="right").astype(np.int64)


def sample_particles(
    previous_particles: FloatArray,
    previous_weights: FloatArray,
    config: TrackerConfig,
    rng: np.random.Generator,
    reference_scale: float | None = None,
) -> FloatArray:
    """Resample parents and return (config.num_particles, 6) Brownian proposals.

    Add independent Gaussian changes with standard deviations motion_std.
    As explicit boundary conventions, clip scale/aspect to at least 1e-6,
    wrap theta to [-pi, pi), and wrap phi to [-pi/2, pi/2). The latter has
    period pi under the notebook's affine convention. Inputs are preserved;
    image-boundary validity is checked later by warp_patch.
    """
    particles = np.asarray(previous_particles, dtype=np.float64)
    weights = np.asarray(previous_weights, dtype=np.float64)
    if particles.ndim != 2 or particles.shape[0] == 0 or particles.shape[1] != 6:
        raise ValueError("previous_particles must have nonempty shape (M, 6).")
    if not np.all(np.isfinite(particles)):
        raise ValueError("Previous particles must contain only finite parameters.")
    if np.any(particles[:, 3:5] <= 0):
        raise ValueError("Previous particle scales and aspect ratios must be positive.")
    if weights.shape != (particles.shape[0],):
        raise ValueError("Provide one weight per previous particle.")

    parents = systematic_resample(weights, config.num_particles, rng)
    proposed = particles[parents].copy()
    noise = rng.normal(
        loc=0.0,
        scale=np.asarray(config.motion_std, dtype=np.float64),
        size=proposed.shape,
    )
    if reference_scale is not None:
        noise[:, 3] *= proposed[:, 3] / reference_scale  # size step grows/shrinks with the box
    proposed += noise
    proposed[:, 3:5] = np.maximum(proposed[:, 3:5], 1e-6)
    proposed[:, 2] = (proposed[:, 2] + np.pi) % (2 * np.pi) - np.pi
    proposed[:, 5] = (proposed[:, 5] + np.pi / 2) % np.pi - np.pi / 2
    return proposed


def copy_appearance(model: AppearanceModel) -> AppearanceModel:
    """Copy all PCA state so saved checkpoints never share mutable arrays."""
    return AppearanceModel(model.mean.copy(), model.basis.copy(),
                           model.singular_values.copy(), float(model.effective_count))


def patch_information(patch: FloatArray) -> PatchInformation:
    """Spatial contrast and smaller gradient-tensor eigenvalue, not PCA rank.

    Measure canonical [0, 1] patches. Mild smoothing reduces pixel-noise effects;
    an averaged tensor avoids scaling the score by the pixel count. Thresholds
    assume the same canonical patch size. Both gradient directions must carry information.
    """
    image = np.asarray(patch, dtype=np.float64)
    if image.ndim != 2 or image.size == 0 or not np.all(np.isfinite(image)):
        raise ValueError('Information checks require a finite, nonempty 2D patch.')
    contrast = float(np.std(image))
    if min(image.shape) < 3:
        return PatchInformation(contrast, 0.)
    smooth = cv2.GaussianBlur(image, (3, 3), .8)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3, scale=1/8)[1:-1, 1:-1]
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3, scale=1/8)[1:-1, 1:-1]
    tensor = np.array([[np.mean(gx * gx), np.mean(gx * gy)],
                       [np.mean(gx * gy), np.mean(gy * gy)]])
    smallest = max(0., float(np.linalg.eigvalsh(tensor)[0]))
    return PatchInformation(contrast, smallest)


def information_is_sufficient(
    information: PatchInformation, reference: PatchInformation | None, config: TrackerConfig,
) -> bool:
    """Require absolute information floors and a fraction of the initial crop."""
    settings = config.recovery
    min_std, min_eigenvalue = settings.min_patch_std, settings.min_texture_eigenvalue
    if reference is not None:
        min_std = max(min_std, settings.min_contrast_ratio * reference.standard_deviation)
        min_eigenvalue = max(min_eigenvalue, settings.min_texture_ratio * reference.min_gradient_eigenvalue)
    return bool(np.isfinite(information.standard_deviation)
                and np.isfinite(information.min_gradient_eigenvalue)
                and information.standard_deviation >= min_std
                and information.min_gradient_eigenvalue >= min_eigenvalue)


def usable_appearance_snapshots(tracker: TrackerState, config: TrackerConfig) -> list[AppearanceSnapshot]:
    """Recheck saved crop information and model means before using the memory.

    Checkpoints without crop-quality metadata cannot be verified and are skipped.
    Exclusion leaves permanent anchors and the sliding-window order untouched.
    """
    reference = tracker.initial_information
    return [snapshot for snapshot in tracker.memory
            if snapshot.crop_information is not None
            and information_is_sufficient(snapshot.crop_information, reference, config)
            and information_is_sufficient(
                patch_information(snapshot.appearance.mean.reshape(config.patch_shape)), reference, config)]


def remember_appearance(
    tracker: TrackerState, frame_index: int, config: TrackerConfig, current_patch: FloatArray,
) -> bool:
    """Save an informative crop/model pair without evicting memory on rejection."""
    information = patch_information(current_patch)
    mean_information = patch_information(tracker.appearance.mean.reshape(config.patch_shape))
    reference = tracker.initial_information
    if not (information_is_sufficient(information, reference, config)
            and information_is_sufficient(mean_information, reference, config)):
        return False
    settings = config.recovery
    anchor = sum(snapshot.is_anchor for snapshot in tracker.memory) < settings.anchor_count
    tracker.memory.append(AppearanceSnapshot(
        tracker.next_snapshot_id, frame_index, copy_appearance(tracker.appearance),
        tracker.last_reliable_state.copy(), anchor, information,
    ))
    tracker.next_snapshot_id += 1
    while sum(not snapshot.is_anchor for snapshot in tracker.memory) > settings.recent_count:
        index = next(i for i, snapshot in enumerate(tracker.memory) if not snapshot.is_anchor)
        tracker.memory.pop(index)
    return True


def gaussian_memory_log_likelihood(
    samples: FloatArray, model: AppearanceModel, config: TrackerConfig,
) -> tuple[FloatArray, FloatArray]:
    """Full Gaussian log density and per-pixel quadratic error for cross-model matching.

    Unlike the local robust score, include log-determinant/normalization terms.
    Recovery deliberately uses a Gaussian score even when local tracking uses
    robust penalties; bounded robust costs are not comparable Gaussian densities.
    """
    coefficients, _, residuals = project_appearance(samples, model)
    d, count = samples.shape
    k = model.basis.shape[1]
    diagonal = np.maximum(model.singular_values**2 / max(model.effective_count, 1.),
                          config.noise_variance)
    quadratic = np.sum(residuals**2, axis=0) / config.noise_variance
    quadratic += np.sum(coefficients**2 / diagonal[:, None], axis=0)
    log_determinant = np.log(diagonal).sum() + (d - k) * np.log(config.noise_variance)
    scores = -.5 * (quadratic + log_determinant + d * np.log(2 * np.pi))
    return scores, quadratic / d


def correlation(samples: FloatArray, template: FloatArray) -> FloatArray:
    """Normalised cross-correlation of each patch column with one template; ignores brightness and contrast."""
    centred = samples - samples.mean(axis=0)
    reference = template - template.mean()
    norms = np.linalg.norm(centred, axis=0) * np.linalg.norm(reference)
    return (reference @ centred) / np.maximum(norms, 1e-12)


def match_appearance_memory(
    samples: FloatArray, tracker: TrackerState, config: TrackerConfig,
) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
    """Match each patch to ONE checkpoint, with higher prior weight on anchors.

    Confidence exp(-quadratic_error/2) is a fit indicator, not a calibrated
    probability of identity. Observed candidates must meet the same spatial
    information floors as saved checkpoints; contrast alone is insufficient
    when a broad PCA subspace also explains smooth background patches.
    """
    count = samples.shape[1]
    scores = np.full(count, -np.inf)
    ranking = np.full(count, -np.inf)
    confidence = np.zeros(count)
    checkpoint_ids = np.full(count, -1, dtype=np.int64)
    snapshots = usable_appearance_snapshots(tracker, config)
    weights = np.array([config.recovery.anchor_weight if s.is_anchor else 1.
                        for s in snapshots], dtype=np.float64)
    if not weights.size:
        return scores, confidence, checkpoint_ids
    weights /= weights.sum()
    contrast = np.std(samples, axis=0)
    # A detailed model can have PCA directions that also explain smooth crops.
    # Verify the observed candidate itself, using the INITIAL crop as reference;
    # a model-relative contrast check alone can accept a floor or cheek patch.
    informative = np.array([
        information_is_sufficient(patch_information(sample.reshape(config.patch_shape)),
                                  tracker.initial_information, config)
        for sample in samples.T
    ], dtype=bool)
    for snapshot, prior in zip(snapshots, weights):
        model_scores, error = gaussian_memory_log_likelihood(samples, snapshot.appearance, config)
        model_scores += np.log(prior)
        reference_contrast = np.std(snapshot.appearance.mean)
        supported = informative & (contrast + 1e-12 >= config.recovery.min_contrast_ratio * reference_contrast)
        better = supported & (model_scores > scores)
        scores[better] = model_scores[better]
        confidence[better] = np.exp(-.5 * error[better])
        checkpoint_ids[better] = snapshot.checkpoint_id
        ranking[supported] = np.maximum(ranking, samples.shape[0] * correlation(samples, snapshot.appearance.mean))[supported]
    return ranking, confidence, checkpoint_ids


def reliable_geometry(
    particles: FloatArray, tracker: TrackerState, config: TrackerConfig, check_step: bool = True,
) -> NDArray[np.bool_]:
    """Guard physical affine extents/area, plus sudden size and position jumps."""
    settings = config.recovery
    extents = np.column_stack((particles[:, 3], particles[:, 3] * particles[:, 4]))
    initial = tracker.initial_state
    initial_area = initial[3]**2 * initial[4]
    valid = np.all(np.isfinite(particles), axis=1) & np.all(extents >= settings.min_extent_pixels, axis=1)
    valid &= particles[:, 3]**2 * particles[:, 4] >= settings.min_area_ratio * initial_area
    if check_step:
        reference = tracker.last_reliable_state
        previous_extents = np.array([reference[3], reference[3] * reference[4]])
        ratios = extents / previous_extents
        valid &= np.all((ratios >= 1 / settings.max_step_ratio)
                        & (ratios <= settings.max_step_ratio), axis=1)
        valid &= np.linalg.norm(particles[:, :2] - reference[:2], axis=1) <= (
            settings.max_jump_ratio * np.linalg.norm(previous_extents))
    return valid


def recovery_candidates(
    frame_shape: tuple[int, int], tracker: TrackerState, config: TrackerConfig,
) -> tuple[FloatArray, float]:
    """Coarse crop grid using trusted sizes, expanding to whole-image search."""
    settings = config.recovery
    h, w = frame_shape
    reference = tracker.last_reliable_state
    center = tracker.candidate_state[:2] if tracker.candidate_state is not None else reference[:2]
    if tracker.lost_frames >= settings.global_after:
        region = (0., float(w - 1), 0., float(h - 1))
    else:
        radius = settings.local_radius * max(reference[3], reference[3] * reference[4])
        radius *= 1 + .25 * tracker.lost_frames
        region = (max(0., center[0] - radius), min(w - 1., center[0] + radius),
                  max(0., center[1] - radius), min(h - 1., center[1] + radius))
    # The initial pose/size always participates, even if the live box has shrunk.
    prototypes, seen = [], set()
    options = [tracker.initial_state, reference]
    options += [s.reference_state for s in usable_appearance_snapshots(tracker, config) if s.is_anchor]
    if tracker.candidate_state is not None:
        options.insert(0, tracker.candidate_state)
    for state in options:
        key = tuple(np.rint(np.log(state[3:5]) / .1).astype(int))
        key += (round(state[2] / .2), round(state[5] / .2))
        if key not in seen:
            prototypes.append(state)
            seen.add(key)
        if len(prototypes) == 4:
            break
    geometries = []
    for prototype in prototypes:
        for factor in settings.scale_factors:
            state = prototype.copy()
            state[3] *= factor
            if reliable_geometry(state[None, :], tracker, config, check_step=False)[0]:
                geometries.append(state)
    if not geometries:
        return np.empty((0, 6)), 1.
    per_geometry = max(1, settings.candidate_budget // len(geometries))
    candidates, refinement_step = [], 1.
    for state in geometries:
        linear = state_to_affine(state)[:, :2]
        margin_x, margin_y = .5 * np.abs(linear).sum(axis=1)
        left, right = max(region[0], margin_x), min(region[1], w - 1 - margin_x)
        top, bottom = max(region[2], margin_y), min(region[3], h - 1 - margin_y)
        if left > right or top > bottom:
            continue
        step = max(2., .3 * min(state[3], state[3] * state[4]))
        nx, ny = max(1, int(np.ceil((right - left) / step)) + 1), max(1, int(np.ceil((bottom - top) / step)) + 1)
        if nx * ny > per_geometry:
            factor = np.sqrt(per_geometry / (nx * ny))
            nx, ny = max(1, int(nx * factor)), max(1, int(ny * factor))
        xs = np.linspace(left, right, nx) if nx > 1 else np.array([(left + right) / 2])
        ys = np.linspace(top, bottom, ny) if ny > 1 else np.array([(top + bottom) / 2])
        refinement_step = max(refinement_step, (right - left) / max(nx - 1, 1),
                              (bottom - top) / max(ny - 1, 1))
        xx, yy = np.meshgrid(xs, ys)
        states = np.repeat(state[None, :], xx.size + 1, axis=0)
        states[:-1, :2] = np.column_stack((xx.ravel(), yy.ravel()))
        states[-1, :2] = center
        candidates.append(states)
    return (np.vstack(candidates) if candidates else np.empty((0, 6))), refinement_step


def coarse_memory_candidates(
    gray_frame: FloatArray, tracker: TrackerState, config: TrackerConfig,
) -> FloatArray:
    """Dense squared-error crop matching supplies coarse search seeds.

    This is not a correlation-filter tracker. It is an efficient sliding crop
    comparison against saved mean images on a downsampled frame. Every seed
    still passes the full-resolution, cross-model PCA verifier below.
    """
    h, w = gray_frame.shape
    ratio = min(1., 320. / max(h, w))
    small = cv2.resize(gray_frame, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    scale_x, scale_y = small.shape[1] / w, small.shape[0] / h
    reference = tracker.last_reliable_state
    center = tracker.candidate_state[:2] if tracker.candidate_state is not None else reference[:2]
    radius = config.recovery.local_radius * max(reference[3], reference[3] * reference[4])
    radius *= 1 + .25 * tracker.lost_frames
    seeds = []
    for snapshot in usable_appearance_snapshots(tracker, config):
        image = snapshot.appearance.mean.reshape(config.patch_shape)
        if np.std(image) < 1e-8:
            continue
        for prototype in (tracker.initial_state, reference):
            for factor in config.recovery.scale_factors:
                state = prototype.copy()
                state[3] *= factor
                tw = max(3, round(state[3] * scale_x))
                th = max(3, round(state[3] * state[4] * scale_y))
                if tw > small.shape[1] or th > small.shape[0]:
                    continue
                template = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32)
                error = cv2.matchTemplate(small, template, cv2.TM_SQDIFF_NORMED)
                if tracker.lost_frames < config.recovery.global_after:
                    xs = (np.arange(error.shape[1]) + tw / 2) / scale_x
                    ys = (np.arange(error.shape[0]) + th / 2) / scale_y
                    error[np.abs(ys - center[1]) > radius, :] = np.inf
                    error[:, np.abs(xs - center[0]) > radius] = np.inf
                for _ in range(4):
                    flat = int(np.argmin(error))
                    y, x = np.unravel_index(flat, error.shape)
                    if not np.isfinite(error[y, x]):
                        break
                    seed = state.copy()
                    seed[:2] = ((x + tw / 2) / scale_x, (y + th / 2) / scale_y)
                    seeds.append(seed)
                    error[max(0, y - th // 2):y + th // 2 + 1,
                          max(0, x - tw // 2):x + tw // 2 + 1] = np.inf
    return np.asarray(seeds, dtype=np.float64).reshape(-1, 6)


def evaluate_recovery_candidates(
    gray_frame: FloatArray, candidates: FloatArray, tracker: TrackerState, config: TrackerConfig,
) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
    patches = np.zeros((int(np.prod(config.patch_shape)), len(candidates)))
    valid = reliable_geometry(candidates, tracker, config, check_step=False)
    for i in np.flatnonzero(valid):
        patch = warp_patch(gray_frame, candidates[i], config.patch_shape)
        if patch is None:
            valid[i] = False
        else:
            patches[:, i] = patch.ravel(order="C")
    scores, confidence = np.full(len(candidates), -np.inf), np.zeros(len(candidates))
    ids = np.full(len(candidates), -1, dtype=np.int64)
    if valid.any():
        scores[valid], confidence[valid], ids[valid] = match_appearance_memory(patches[:, valid], tracker, config)
    return scores, confidence, ids


def state_iou(first: FloatArray, second: FloatArray) -> float:
    """Axis-aligned overlap used only to distinguish separate recovery peaks."""
    a, b = state_to_corners(first), state_to_corners(second)
    low_a, high_a, low_b, high_b = a.min(axis=0), a.max(axis=0), b.min(axis=0), b.max(axis=0)
    intersection = np.maximum(0., np.minimum(high_a, high_b) - np.maximum(low_a, low_b)).prod()
    union = (high_a - low_a).prod() + (high_b - low_b).prod() - intersection
    return float(intersection / union) if union > 0 else 0.


def recovery_peaks(candidates: FloatArray, scores: FloatArray, limit: int = 3) -> list[int]:
    """Do not treat overlapping boxes on the same object as independent peaks."""
    chosen = []
    for index in np.argsort(-scores):
        if not np.isfinite(scores[index]):
            break
        if all(state_iou(candidates[index], candidates[old]) < .3 for old in chosen):
            chosen.append(int(index))
            if len(chosen) == limit:
                break
    return chosen


def recovery_result(
    tracker: TrackerState, frame_index: int, status: str, confidence: float = 0.,
    checkpoint_id: int | None = None, likelihood: float | None = None,
) -> TrackingResult:
    return TrackingResult(frame_index, tracker.estimate.copy(), state_to_corners(tracker.estimate),
                          likelihood, tracker.appearance.basis.shape[1], status, confidence,
                          checkpoint_id, len(tracker.memory))


def recover_tracker(
    gray_frame: FloatArray, tracker: TrackerState, frame_index: int, config: TrackerConfig,
) -> TrackingResult:
    """Match trusted snapshots without learning, and require sustained recovery."""
    settings = config.recovery
    tracker.mode = "recovery"
    tracker.pending_patches.clear()
    tracker.lost_frames += 1
    tracker.estimate = tracker.last_reliable_state.copy()
    due = (tracker.lost_frames == 1 or tracker.confirmation_hits > 0
           or tracker.lost_frames % settings.search_interval == 0)
    if not due:
        return recovery_result(tracker, frame_index, "lost")
    candidates, step = recovery_candidates(gray_frame.shape, tracker, config)
    coarse_seeds = coarse_memory_candidates(gray_frame, tracker, config)
    candidates = np.vstack((candidates, coarse_seeds))
    scores, confidence, ids = evaluate_recovery_candidates(gray_frame, candidates, tracker, config)
    # Refine only a few promising, spatially distinct regions. No frame-sized
    # array of image patches is retained after each scoring batch.
    # Keep all original size/pose hypotheses during refinement; a coarse
    # spatial hit alone must not lock the search to the wrong scale.
    geometries = []
    seen = set()
    for state in candidates:
        key = tuple(np.round(state[2:], 8))
        if key not in seen:
            geometries.append(state.copy())
            seen.add(key)
    for level in range(7):
        peaks = recovery_peaks(candidates, scores)
        if not peaks:
            break
        step = max(.125, step / 2)
        refined = []
        for index in peaks:
            center = candidates[index, :2]
            sizes = [state.copy() for state in geometries]
            # Refine size, aspect, and in-plane rotation as well as location.
            # Coordinate-wise trials keep the search bounded without freezing
            # the pose that happened to be best on the coarse crop grid.
            for parameter, increment in ((3, .10), (4, .15), (2, .15)):
                for direction in (-1., 1.):
                    state = candidates[index].copy()
                    delta = direction * increment / (2**level)
                    if parameter == 2:
                        state[parameter] += delta
                    else:
                        state[parameter] *= np.exp(delta)
                    sizes.append(state)
            sizes.append(candidates[index].copy())
            for dx in (-step, 0., step):
                for dy in (-step, 0., step):
                    for geometry in sizes:
                        state = geometry.copy()
                        state[:2] = center + (dx, dy)
                        refined.append(state)
        refined = np.asarray(refined)
        new_scores, new_confidence, new_ids = evaluate_recovery_candidates(gray_frame, refined, tracker, config)
        candidates = np.vstack((candidates, refined))
        scores, confidence, ids = (np.concatenate((old, new)) for old, new in
                                  [(scores, new_scores), (confidence, new_confidence), (ids, new_ids)])
    peaks = recovery_peaks(candidates, scores, limit=2)
    if not peaks:
        tracker.confirmation_hits = 0
        tracker.confirmation_confidences.clear()
        tracker.candidate_state = None
        tracker.candidate_snapshot_id = None
        return recovery_result(tracker, frame_index, "lost")
    best = peaks[0]
    margin = ((scores[best] - scores[peaks[1]]) / np.prod(config.patch_shape)
              if len(peaks) > 1 else np.inf)
    candidate = candidates[best].copy()
    consistent = tracker.candidate_state is not None and tracker.candidate_snapshot_id == ids[best]
    if consistent:
        previous = tracker.candidate_state
        consistent = (np.linalg.norm(candidate[:2] - previous[:2]) <= .5 * max(previous[3], previous[3] * previous[4])
                      and abs(np.log(candidate[3] / previous[3])) < np.log(1.5)
                      and abs(np.log(candidate[4] / previous[4])) < np.log(1.5))
    # Enter confirmation at the high threshold. Once a candidate is consistent,
    # permit small dips, but require the full window's average to remain high.
    threshold = .9 * settings.recovery_confidence if consistent else settings.recovery_confidence
    if confidence[best] < threshold or margin < settings.match_margin:
        tracker.confirmation_hits = 0
        tracker.confirmation_confidences.clear()
        tracker.candidate_state = None
        tracker.candidate_snapshot_id = None
        return recovery_result(tracker, frame_index, "lost", float(confidence[best]))
    history = tracker.confirmation_confidences if consistent else []
    tracker.confirmation_confidences = (history + [float(confidence[best])])[-settings.confirm_frames:]
    tracker.confirmation_hits = len(tracker.confirmation_confidences)
    tracker.candidate_state, tracker.candidate_snapshot_id = candidate.copy(), int(ids[best])
    tracker.estimate = candidate
    checkpoint_id = int(ids[best])
    confirmed_fit = float(np.mean(tracker.confirmation_confidences))
    if tracker.confirmation_hits < settings.confirm_frames or confirmed_fit < settings.recovery_confidence:
        return recovery_result(tracker, frame_index, "recovering", float(confidence[best]), checkpoint_id)
    snapshot = next(s for s in tracker.memory if s.checkpoint_id == checkpoint_id)
    tracker.appearance = copy_appearance(snapshot.appearance)
    tracker.particles = np.repeat(candidate[None, :], config.num_particles, axis=0)
    tracker.weights = np.full(config.num_particles, 1. / config.num_particles)
    tracker.last_reliable_state = candidate.copy()
    tracker.mode, tracker.lost_frames, tracker.confirmation_hits = "tracking", 0, 0
    tracker.confirmation_confidences.clear()
    tracker.candidate_state, tracker.candidate_snapshot_id = None, None
    tracker.learning_holdoff = settings.warmup_frames
    patch = warp_patch(gray_frame, candidate, config.patch_shape)
    likelihood = float(appearance_log_likelihood(patch.reshape(-1, 1), tracker.appearance, config)[0])
    return recovery_result(tracker, frame_index, "recovered", confirmed_fit, checkpoint_id, likelihood)


def score_particles(
    gray_frame: FloatArray,
    particles: FloatArray,
    model: AppearanceModel,
    config: TrackerConfig,
) -> tuple[FloatArray, FloatArray]:
    """Return patch columns (d, N) and log scores (N,); invalid scores are -inf."""
    dimension = int(np.prod(config.patch_shape))
    patches = np.zeros((dimension, len(particles)), dtype=np.float64)
    valid = np.zeros(len(particles), dtype=bool)
    for index, particle in enumerate(particles):
        patch = warp_patch(gray_frame, particle, config.patch_shape)
        if patch is not None:
            patches[:, index] = patch.ravel(order="C")
            valid[index] = True

    log_scores = np.full(len(particles), -np.inf, dtype=np.float64)
    if valid.any():
        log_scores[valid] = appearance_log_likelihood(
            patches[:, valid], model, config
        )
    return patches, log_scores


def initialize_tracker(
    first_gray_frame: FloatArray,
    initial_bbox: tuple[float, float, float, float],
    config: TrackerConfig,
) -> TrackerState:
    """Initialize one particle, an empty eigenspace, and an empty update buffer."""
    estimate = bbox_to_state(initial_bbox)
    patch = warp_patch(first_gray_frame, estimate, config.patch_shape)
    if patch is None:
        raise ValueError("The initial target patch is outside the image.")
    tracker = TrackerState(
        particles=estimate[None, :].copy(),
        weights=np.ones(1, dtype=np.float64),
        estimate=estimate.copy(),
        appearance=initialize_appearance(patch),
        initial_state=estimate.copy(),
    )
    if config.enable_recovery:
        tracker.last_reliable_state = estimate.copy()
        tracker.initial_information = patch_information(patch)
        if not reliable_geometry(estimate[None, :], tracker, config)[0]:
            raise ValueError('Initial target is smaller than the recovery extent limits.')
        remember_appearance(tracker, 0, config, patch)
    return tracker


def track_frame(
    gray_frame: FloatArray,
    tracker: TrackerState,
    frame_index: int,
    config: TrackerConfig,
    rng: np.random.Generator,
) -> TrackingResult:
    """Track normally, or match the saved appearance bank while learning is paused."""
    if config.enable_recovery and tracker.mode != 'tracking':
        return recover_tracker(gray_frame, tracker, frame_index, config)
    particles = sample_particles(tracker.particles, tracker.weights, config, rng, tracker.initial_state[3])
    patches, log_scores = score_particles(gray_frame, particles, tracker.appearance, config)
    confidence = None
    if config.enable_recovery:
        # Inspect the best prediction BEFORE geometry filtering: otherwise the
        # minimum-area guard would hide the very shrinkage that triggers recovery.
        if np.any(np.isfinite(log_scores)):
            predicted = particles[int(np.argmax(log_scores))]
            initial = tracker.initial_state
            area_ratio = (predicted[3]**2 * predicted[4]) / (initial[3]**2 * initial[4])
            if area_ratio < config.recovery.min_area_ratio:
                return recover_tracker(gray_frame, tracker, frame_index, config)
        log_scores[~reliable_geometry(particles, tracker, config)] = -np.inf
        if not np.any(np.isfinite(log_scores)):
            # Invalid/out-of-frame proposals alone do not signal a size collapse.
            # Hold the previous prediction and skip learning on this frame.
            tracker.pending_patches.clear()
            return TrackingResult(
                frame_index, tracker.estimate.copy(), state_to_corners(tracker.estimate),
                None, tracker.appearance.basis.shape[1], confidence=0.,
                memory_size=len(tracker.memory),
            )
    weights = normalize_log_weights(log_scores)
    best_index = int(np.argmax(weights))
    estimate = particles[best_index].copy()
    if config.enable_recovery:
        _, fit, _ = match_appearance_memory(patches[:, best_index:best_index + 1], tracker, config)
        confidence = float(fit[0])
        # Confidence is diagnostic during tracking, not a fallback trigger.
        tracker.last_reliable_state = estimate.copy()

    if config.enable_recovery and tracker.learning_holdoff > 0:
        tracker.pending_patches.clear()
        tracker.learning_holdoff -= 1
    else:
        tracker.pending_patches.append(patches[:, best_index].copy())
        if len(tracker.pending_patches) >= config.batch_size:
            batch = np.column_stack(tracker.pending_patches)
            tracker.appearance = incremental_pca_update(tracker.appearance, batch, config)
            tracker.pending_patches.clear()
            if config.enable_recovery and confidence >= config.recovery.tracking_confidence:
                remember_appearance(tracker, frame_index, config,
                                    patches[:, best_index].reshape(config.patch_shape))

    tracker.particles = particles
    tracker.weights = weights
    tracker.estimate = estimate
    return TrackingResult(
        frame_index=frame_index,
        estimate=estimate.copy(),
        corners=state_to_corners(estimate),
        best_log_likelihood=float(log_scores[best_index]),
        num_components=tracker.appearance.basis.shape[1],
        confidence=confidence,
        memory_size=len(tracker.memory),
    )


def run_tracker(
    frames: Iterable[ImageArray],
    initial_bbox: tuple[float, float, float, float],
    config: TrackerConfig | None = None,
) -> Iterator[TrackingResult]:
    """Yield one result per input frame, including the initialized first frame."""
    if config is None:
        config = TrackerConfig()
    rng = np.random.default_rng(config.seed)
    frame_iterator = iter(frames)
    try:
        first_frame = next(frame_iterator)
    except StopIteration:
        raise ValueError("The sequence contains no frames.") from None

    tracker = initialize_tracker(preprocess_frame(first_frame), initial_bbox, config)
    yield TrackingResult(
        frame_index=0,
        estimate=tracker.estimate.copy(),
        corners=state_to_corners(tracker.estimate),
        best_log_likelihood=None,
        num_components=0,
        confidence=1.0 if config.enable_recovery else None,
        memory_size=len(tracker.memory),
    )
    for frame_index, frame in enumerate(frame_iterator, start=1):
        yield track_frame(
            preprocess_frame(frame), tracker, frame_index, config, rng
        )


def plot_tracking(
    frame: ImageArray, result: TrackingResult, ax=None
):
    """Draw a result polygon on its matching grayscale/BGR source frame."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else frame
    ax.imshow(image, cmap="gray" if frame.ndim == 2 else None)
    polygon = np.vstack((result.corners, result.corners[0]))
    ax.plot(polygon[:, 0], polygon[:, 1], color="red", linewidth=2)
    ax.set_title(
        f"Frame {result.frame_index} | {result.num_components} eigenvectors"
    )
    ax.axis("off")
    return ax


def plot_appearance(
    model: AppearanceModel, patch_shape: tuple[int, int]
):
    """Display the mean patch and currently retained basis vectors."""
    import matplotlib.pyplot as plt

    images = [model.mean, *model.basis.T]
    fig, axes = plt.subplots(
        1, len(images), figsize=(max(4, 2 * len(images)), 2.5), squeeze=False
    )
    for index, (ax, vector) in enumerate(zip(axes[0], images)):
        ax.imshow(vector.reshape(patch_shape, order="C"), cmap="gray")
        ax.set_title("Mean" if index == 0 else f"Basis {index}")
        ax.axis("off")
    fig.tight_layout()
    return fig


@dataclass
class SavedTrackingVideo:
    video_path: Path
    frames_directory: Path | None
    results: list[TrackingResult]
    fps: float
    diagnostics_path: Path | None = None


def read_first_video_frame(video_path: str | Path) -> tuple[ImageArray, float]:
    """Read the first BGR frame and the source FPS, releasing the capture."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(video_path)
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {video_path}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("The video contains no decodable frames.")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        return frame, fps if np.isfinite(fps) and fps > 0 else 30.0
    finally:
        capture.release()


def bbox_from_four_points(
    points: FloatArray, frame_shape: tuple[int, ...]
) -> tuple[float, float, float, float]:
    """Return the axis-aligned enclosing (left, top, width, height) box."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (4, 2) or not np.all(np.isfinite(points)):
        raise ValueError("Select exactly four finite (x, y) points.")
    if np.unique(points, axis=0).shape[0] != 4:
        raise ValueError("Select four distinct points.")
    height, width = frame_shape[:2]
    if (np.any(points < 0) or np.any(points[:, 0] > width - 1)
            or np.any(points[:, 1] > height - 1)):
        raise ValueError("Every selected point must lie inside the first frame.")
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    if right <= left or bottom <= top:
        raise ValueError("The selected points must enclose a nonzero-area box.")
    return float(left), float(top), float(right - left), float(bottom - top)


def select_bbox_from_video(
    video_path: str | Path,
    max_display_size: tuple[int, int] = (1100, 750),
) -> tuple[tuple[float, float, float, float], FloatArray]:
    """Open a local window; four left-clicks select and return the initial box.

    Click the target's four corners in any order. Right-click undoes a point,
    R resets, and Esc cancels. Display coordinates are mapped to source pixels.
    The kernel must run in a desktop session with OpenCV GUI support.
    """
    import os
    import sys

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("Use a local desktop notebook kernel for the selection window.")
    if len(max_display_size) != 2 or min(max_display_size) <= 0:
        raise ValueError("max_display_size must contain positive width and height.")
    frame, _ = read_first_video_frame(video_path)
    height, width = frame.shape[:2]
    ratio = min(1.0, max_display_size[0] / width, max_display_size[1] / height)
    display_width = max(1, round(width * ratio))
    display_height = max(1, round(height * ratio))
    preview = cv2.resize(frame, (display_width, display_height))
    scale_x, scale_y = display_width / width, display_height / height
    points = []
    window = "Select four target corners | right-click: undo | R: reset | Esc: cancel"

    def on_mouse(event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            if 0 <= x < display_width and 0 <= y < display_height:
                points.append((x / scale_x, y / scale_y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(window, on_mouse)
        while True:
            canvas = preview.copy()
            for number, (x, y) in enumerate(points, start=1):
                location = (round(x * scale_x), round(y * scale_y))
                cv2.circle(canvas, location, 5, (0, 255, 255), -1)
                cv2.putText(canvas, str(number), (location[0] + 7, location[1] - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
            cv2.putText(canvas, f"Select target corners: {len(points)}/4", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                raise RuntimeError("Selection cancelled. Rerun this cell to select again.")
            if key in (ord("r"), ord("R")):
                points.clear()
            try:
                visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = -1
            if visible < 1:
                raise RuntimeError("Selection window closed. Rerun this cell to select again.")
            if len(points) == 4:
                try:
                    bbox = bbox_from_four_points(np.asarray(points), frame.shape)
                except ValueError as error:
                    print(f"{error} Please select four corners again.")
                    points.clear()
                    continue
                return bbox, np.asarray(points, dtype=np.float64)
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass  # The user may already have closed the native window.


def annotate_tracking_frame(frame: ImageArray, result: TrackingResult) -> ImageArray:
    """Draw the predicted affine box and frame number on a BGR copy."""
    if frame.ndim == 2:
        annotated = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        annotated = frame.copy()
    polygon = np.rint(result.corners).astype(np.int32).reshape(-1, 1, 2)
    color = {'tracking': (0, 255, 0), 'recovering': (0, 255, 255),
             'recovered': (255, 255, 0), 'lost': (0, 0, 255)}[result.status]
    cv2.polylines(annotated, [polygon], True, color, 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Frame {result.frame_index}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2, cv2.LINE_AA)
    if result.confidence is not None:
        label = f'{result.status.upper()} | fit {result.confidence:.2f}'
        cv2.putText(annotated, label, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    return annotated


def track_and_save_video(
    video_path: str | Path,
    initial_bbox: tuple[float, float, float, float],
    config: TrackerConfig | None = None,
    output_directory: str | Path = "output",
    max_frames: int | None = None,
    save_frames: bool = True,
    codec: str = "vp09",
    progress_every: int = 100,
) -> SavedTrackingVideo:
    """Track and stream annotated frames into a new output folder and MP4.

    VP9 MP4 supports playback in modern notebook browsers. Use codec='mp4v'
    if the local OpenCV build lacks a VP9 encoder. FPS follows the source.
    Optional JPEGs retain original size. Odd dimensions are padded by one
    pixel on the right/bottom for video encoding. The video contains no audio.
    """
    from itertools import tee
    from tempfile import mkdtemp

    if config is None:
        config = TrackerConfig()
    if max_frames is not None and (
        isinstance(max_frames, (bool, np.bool_))
        or not isinstance(max_frames, (int, np.integer)) or max_frames <= 0
    ):
        raise ValueError("max_frames must be a positive integer or None.")
    if len(codec) != 4:
        raise ValueError("codec must be a four-character video codec.")
    first_frame, fps = read_first_video_frame(video_path)
    height, width = first_frame.shape[:2]
    initial_state = bbox_to_state(initial_bbox)
    if warp_patch(preprocess_frame(first_frame), initial_state, config.patch_shape) is None:
        raise ValueError("The initial box must produce a valid patch inside the first frame.")

    output_root = Path(output_directory)
    output_root.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix=f"{Path(video_path).stem}_tracking_", dir=str(output_root)))
    output_video = run_directory / f"{Path(video_path).stem}_tracked.mp4"
    frames_directory = run_directory / "frames" if save_frames else None
    if frames_directory is not None:
        frames_directory.mkdir()
    encoded_size = (width + width % 2, height + height % 2)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*codec), fps, encoded_size)
    frames = iter_video_frames(video_path, max_frames=max_frames)
    results = []
    try:
        if not writer.isOpened():
            raise OSError(f"Cannot open encoder {codec!r}. Try VIDEO_CODEC = 'mp4v'.")
        # tee shares each decoded frame; zip keeps the two branches in step,
        # so at most one source frame is buffered rather than the whole video.
        source_frames, tracker_frames = tee(frames)
        for frame, result in zip(source_frames, run_tracker(tracker_frames, initial_bbox, config)):
            if frame.shape[:2] != (height, width):
                raise ValueError("All video frames must have the same dimensions.")
            annotated = annotate_tracking_frame(frame, result)
            if frames_directory is not None:
                frame_path = frames_directory / f"frame_{result.frame_index:06d}.jpg"
                if not cv2.imwrite(str(frame_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not save annotated frame: {frame_path}")
            encoded = annotated
            if width % 2 or height % 2:
                encoded = cv2.copyMakeBorder(annotated, 0, height % 2, 0, width % 2,
                                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
            writer.write(encoded)
            results.append(result)
            if progress_every > 0 and len(results) % progress_every == 0:
                print(f"Processed {len(results)} frames...")
    finally:
        writer.release()
        frames.close()
    if not results or not output_video.is_file() or output_video.stat().st_size == 0:
        raise OSError("No tracking video was written.")
    import csv
    diagnostics_path = run_directory / 'tracking.csv'
    with diagnostics_path.open('w', newline='') as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(['frame', 'status', 'confidence', 'snapshot_id', 'memory_size',
                             'cx', 'cy', 'theta', 'scale', 'aspect', 'phi', 'num_components'])
        for result in results:
            csv_writer.writerow([result.frame_index, result.status, result.confidence,
                                 result.matched_snapshot_id, result.memory_size,
                                 *result.estimate, result.num_components])
    return SavedTrackingVideo(output_video, frames_directory, results, fps, diagnostics_path)
