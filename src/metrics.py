"""COD metrics, computed at GT mask resolution."""
import numpy as np


def iou(pred_bin: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over union of the thresholded prediction."""
    raise NotImplementedError


def f_measure(pred_bin: np.ndarray, gt: np.ndarray, beta2: float = 0.3) -> float:
    """F-measure with beta^2 = 0.3, the usual value in COD papers."""
    raise NotImplementedError


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean absolute error on the raw probability map."""
    raise NotImplementedError


def s_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Structure measure (Fan et al. 2017) on the raw map."""
    raise NotImplementedError


def e_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    """Enhanced-alignment measure (Fan et al. 2018) on the raw map."""
    raise NotImplementedError


def confusion(pred_bin: np.ndarray, gt: np.ndarray) -> dict:
    """Pixel-level TP/FP/FN/TN counts."""
    raise NotImplementedError
