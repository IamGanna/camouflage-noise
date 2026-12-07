"""Camouflaged-object detection metrics for maps aligned to the reference mask.

Binary masks use 0 for background and 1 for foreground.
"""
import numpy as np


_EPS = np.finfo(np.float64).eps


def _check_grid(pred: np.ndarray, gt: np.ndarray) -> None:
    if pred.ndim != 2 or pred.shape != gt.shape or pred.size == 0:
        raise ValueError("Prediction and reference must be nonempty 2D arrays of the same shape.")


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == bool:
        return mask
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Binary masks must contain only 0 or 1.")
    return mask.astype(bool)


def _score_inputs(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _check_grid(pred, gt)
    scores = pred.astype(np.float64, copy=False)
    if not (0 <= scores.min() and scores.max() <= 1):
        raise ValueError("Prediction scores must be finite and in [0, 1].")
    return scores, _binary_mask(gt)


def iou(pred_bin: np.ndarray, gt: np.ndarray) -> float:
    """Measure binary mask overlap, counting two all-background masks as a match."""
    counts = confusion(pred_bin, gt)
    union = counts["TP"] + counts["FP"] + counts["FN"]
    return counts["TP"] / union if union else 1.0


def f_measure(pred_bin: np.ndarray, gt: np.ndarray, beta2: float = 0.3) -> float:
    """Combine precision and recall for binary masks, with zero for no matches."""
    counts = confusion(pred_bin, gt)
    if counts["TP"] == 0:
        return 0.0
    weighted_matches = (1 + beta2) * counts["TP"]
    return weighted_matches / (weighted_matches + counts["FP"] + beta2 * counts["FN"])


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean absolute error on the raw probability map."""
    scores, mask = _score_inputs(pred, gt)
    return float(np.abs(scores - mask).mean())


def s_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Structure measure (Fan et al. 2017) on the raw map."""
    scores, mask = _score_inputs(pred, gt)
    foreground_fraction = mask.mean()
    if foreground_fraction == 0:
        return float(1 - scores.mean())
    if foreground_fraction == 1:
        return float(scores.mean())

    object_score = (
        foreground_fraction * _object_similarity(scores[mask])
        + (1 - foreground_fraction) * _object_similarity(1 - scores[~mask])
    )

    # Split at the rounded foreground center and weight each region by its area.
    center_y, center_x = np.rint(np.argwhere(mask).mean(axis=0)).astype(int) + 1
    region_score = 0.0
    for rows in (slice(None, center_y), slice(center_y, None)):
        for cols in (slice(None, center_x), slice(center_x, None)):
            local_scores = scores[rows, cols]
            region_score += (
                local_scores.size / scores.size
                * _region_similarity(local_scores, mask[rows, cols])
            )

    return max(0.0, float((object_score + region_score) / 2))


def _object_similarity(scores: np.ndarray) -> float:
    """Reward high, consistent scores within the chosen part of the mask."""
    mean = scores.mean()
    spread = scores.std(ddof=1) if scores.size > 1 else 0.0
    return 2 * mean / (1 + mean * mean + spread + _EPS)


def _region_similarity(scores: np.ndarray, mask: np.ndarray) -> float:
    """Compare the means and variation of the scores and labels in one region."""
    if scores.size == 0:
        return 0.0

    score_mean, mask_mean = scores.mean(), mask.mean()
    score_difference = scores - score_mean
    mask_difference = mask - mask_mean
    divisor = max(1, scores.size - 1)
    covariance = np.sum(score_difference * mask_difference) / divisor
    total_variance = np.sum(score_difference**2 + mask_difference**2) / divisor
    numerator = 4 * score_mean * mask_mean * covariance
    denominator = (score_mean**2 + mask_mean**2) * total_variance
    if denominator == 0:
        return 1.0
    return numerator / (denominator + _EPS)


def e_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Adaptive E-measure using scores at or above twice their mean, capped at 1."""
    scores, mask = _score_inputs(pred, gt)
    detected = scores >= min(2 * scores.mean(), 1.0)
    foreground_fraction = mask.mean()
    if foreground_fraction in (0, 1):
        enhanced_sum = np.count_nonzero(detected == mask)
    else:
        # Compare the centered masks to capture local and whole-image agreement.
        pred_centered = detected - detected.mean()
        gt_centered = mask - foreground_fraction
        alignment = 2 * pred_centered * gt_centered / (
            pred_centered**2 + gt_centered**2 + _EPS
        )
        enhanced_sum = np.sum(((alignment + 1) / 2) ** 2)

    # The reference implementation uses N - 1. Use 1 for a single-pixel image.
    return float(enhanced_sum / max(1, mask.size - 1))


def confusion(pred_bin: np.ndarray, gt: np.ndarray) -> dict:
    """Count TP/FP/FN/TN pixels after the caller thresholds the prediction."""
    _check_grid(pred_bin, gt)
    pred = _binary_mask(pred_bin)
    mask = _binary_mask(gt)
    tp = np.count_nonzero(pred & mask)
    fp = np.count_nonzero(pred) - tp
    fn = np.count_nonzero(mask) - tp
    tn = mask.size - tp - fp - fn
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
