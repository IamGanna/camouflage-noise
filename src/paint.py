"""Composite a texture into the object mask."""
import cv2
import numpy as np

SHADING_SIGMA = 5  # px; blur keeps the big 3D light/shadow but drops the object's own fine pattern


def feather(mask: np.ndarray, px: int) -> np.ndarray:
    """Soft mask edge so the pasted texture has no hard border for the detector to find."""
    alpha = mask.astype(np.float32)
    if px <= 0:
        return alpha
    return cv2.GaussianBlur(alpha, (2 * px + 1, 2 * px + 1), 0)


def paint(image_lab: np.ndarray, texture_lab: np.ndarray, mask: np.ndarray, feather_px: int) -> np.ndarray:
    """Fill the mask with texture x the object's normalized luminance, keeping its 3D shading."""
    if not mask.any():
        return image_lab.copy()  # nothing to paint (also avoids dividing by an empty mean)
    lightness = image_lab[..., 0]
    smooth = cv2.GaussianBlur(lightness, (0, 0), SHADING_SIGMA)
    # Shading = 1 where the object has its average brightness, >1 on lit parts, <1 in shadow.
    shading = smooth / max(float(smooth[mask > 0].mean()), 1e-6)

    painted = texture_lab.copy()
    painted[..., 0] = np.clip(texture_lab[..., 0] * shading, 0.0, 100.0)

    alpha = feather(mask, feather_px)[..., None]
    return (alpha * painted + (1 - alpha) * image_lab).astype(np.float32)
