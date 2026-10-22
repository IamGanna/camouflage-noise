"""Resize, mask cleaning, Lab conversion, background ring and windowing."""
import numpy as np


def resize(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize to SINet-V2's input size; nearest-neighbour for the mask so it stays binary."""
    raise NotImplementedError


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Morphological open/close + hole filling to remove annotation noise."""
    raise NotImplementedError


def rgb_to_lab(image: np.ndarray) -> np.ndarray:
    """Lab separates lightness from colour, so textures match colours more naturally."""
    raise NotImplementedError


def lab_to_rgb(image_lab: np.ndarray) -> np.ndarray:
    """Clip Lab to valid ranges first, otherwise the conversion produces garbage colours."""
    raise NotImplementedError


def background_ring(mask: np.ndarray, width: int = 20) -> np.ndarray:
    """Dilated mask minus mask; falls back to the whole non-mask area if the ring is tiny."""
    raise NotImplementedError


def hann_window(h: int, w: int) -> np.ndarray:
    """2D Hann window; applied before the FFT to avoid edge artifacts."""
    raise NotImplementedError
