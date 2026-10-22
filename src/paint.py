"""Composite a texture into the object mask."""
import numpy as np


def feather(mask: np.ndarray, px: int) -> np.ndarray:
    """Soft mask edge so the pasted texture has no hard border for the detector to find."""
    raise NotImplementedError


def paint(image_lab: np.ndarray, texture_lab: np.ndarray, mask: np.ndarray, feather_px: int) -> np.ndarray:
    """Fill the mask with texture x the object's normalized luminance, keeping its 3D shading."""
    raise NotImplementedError
