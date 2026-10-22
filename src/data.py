"""COD10K loading, subset selection and dataset statistics."""
import numpy as np


def list_images(data_dir: str) -> list[str]:
    """Return sorted image ids so the subset is the same on every machine."""
    raise NotImplementedError


def select_subset(image_ids: list[str], n: int, seed: int = 0) -> list[str]:
    """Pick a fixed random subset so all methods are compared on the same images."""
    raise NotImplementedError


def load_pair(data_dir: str, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGB image (float32 in [0, 1]) and its GT mask (uint8 {0, 1})."""
    raise NotImplementedError


def dataset_stats(data_dir: str, image_ids: list[str]) -> dict:
    """Category counts and object sizes, needed for the dataset slide."""
    raise NotImplementedError
