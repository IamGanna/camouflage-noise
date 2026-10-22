"""Wrapper around the official pretrained SINet-V2 (inference only, no training)."""
import numpy as np


def load_model(repo_dir: str, weights_path: str, device: str = "cuda"):
    """Import SINet-V2 from external/SINet-V2 without editing it, and load the weights."""
    raise NotImplementedError


def predict(model, image: np.ndarray, size: int = 352) -> np.ndarray:
    """Return a raw HxW probability map in [0, 1] at the input image's resolution."""
    raise NotImplementedError
