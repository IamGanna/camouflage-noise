"""Resize, mask cleaning, Lab conversion, background ring and windowing."""
import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

MIN_RING_PIXELS = 1000  # about 1% of a 352x352 image


def resize(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize to SINet-V2's input size; nearest-neighbour for the mask so it stays binary."""
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return image, mask


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Morphological open/close + hole filling to remove annotation noise."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # removes small specks
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)  # closes small gaps
    if cleaned.sum() == 0:
        return mask  # the object was so small that opening erased it: keep the original

    # Fill holes: flood-fill the background from a border pixel, then every 0 it did not reach is a hole.
    # The 1-pixel padding makes sure the corner we start from is background.
    padded = np.pad(cleaned, 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    cleaned[holes] = 1
    return cleaned


def rgb_to_lab(image: np.ndarray) -> np.ndarray:
    """Lab separates lightness from colour, so textures match colours more naturally."""
    # skimage ranges: L in [0, 100], a and b about [-128, 127]. The gatys generator expects these.
    return rgb2lab(image).astype(np.float32)


def lab_to_rgb(image_lab: np.ndarray) -> np.ndarray:
    """Clip Lab to valid ranges first, otherwise the conversion produces garbage colours."""
    lab = image_lab.astype(np.float64).copy()
    lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
    lab[..., 1:] = np.clip(lab[..., 1:], -128.0, 127.0)
    return np.clip(lab2rgb(lab), 0.0, 1.0).astype(np.float32)


def background_ring(mask: np.ndarray, width: int = 20) -> np.ndarray:
    """Dilated mask minus mask; falls back to the whole non-mask area if the ring is tiny."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    ring = cv2.dilate(mask, kernel) * (1 - mask)
    if ring.sum() < MIN_RING_PIXELS:
        ring = (1 - mask).astype(np.uint8)  # large object: use everything outside it
    return ring


def hann_window(h: int, w: int) -> np.ndarray:
    """2D Hann window; applied before the FFT to avoid edge artifacts."""
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
