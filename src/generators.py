"""Texture generators. All share one signature and return an HxWx3 float32 Lab texture."""
import numpy as np


def generate_random(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray:
    """Baseline: Gaussian noise with the background's per-channel Lab mean/std."""
    raise NotImplementedError


def generate_spectral(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray:
    """Random-phase noise (Galerne et al. 2011): keep FFT amplitude, randomize phase, then histogram-match."""
    raise NotImplementedError


def generate_gatys(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray:
    """Gatys et al. 2015: optimize noise so its VGG-19 Gram matrices match the background's."""
    raise NotImplementedError


# 'original' is not here: it is the unmodified image, handled in run_generate.py.
GENERATORS = {
    "random": generate_random,
    "spectral": generate_spectral,
    "gatys": generate_gatys,
}
