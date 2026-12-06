"""COD10K loading, subset selection and dataset statistics."""
from pathlib import Path

import cv2
import numpy as np

# Official COD10K-v3 layout: data/COD10K-v3/Test/Image/*.jpg and data/COD10K-v3/Test/GT_Object/*.png
IMG_DIR = "Test/Image"
GT_DIR = "Test/GT_Object"


def list_images(data_dir: str) -> list[str]:
    """Return sorted image ids so the subset is the same on every machine."""
    gt_ids = {p.stem for p in Path(data_dir, GT_DIR).glob("*.png")}
    # Keep only camouflaged images ("-CAM-") that have a mask; "-NonCAM-" images are not camouflage scenes.
    return sorted(p.stem for p in Path(data_dir, IMG_DIR).glob("*.jpg")
                  if p.stem in gt_ids and "-CAM-" in p.stem)


def select_subset(image_ids: list[str], n: int, seed: int = 0) -> list[str]:
    """Pick a fixed random subset so all methods are compared on the same images."""
    # Shuffle once with a fixed seed and take the first n (not sorted afterwards): a smaller n is then
    # always the start of a bigger one, so a --n 5 smoke test uses the first 5 real images, gatys gets
    # the first gatys.n_images, and every image keeps the same position (= seed) in every run.
    order = np.random.default_rng(seed).permutation(len(image_ids))
    return [image_ids[i] for i in order[:n]]


def load_pair(data_dir: str, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGB image (float32 in [0, 1]) and its GT mask (uint8 {0, 1})."""
    image = cv2.imread(str(Path(data_dir, IMG_DIR, image_id + ".jpg")), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(Path(data_dir, GT_DIR, image_id + ".png")), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise FileNotFoundError(f"Missing image or mask for {image_id} in {data_dir}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0  # OpenCV loads BGR
    mask = (mask > 127).astype(np.uint8)
    return image, mask


def dataset_stats(data_dir: str, image_ids: list[str]) -> dict:
    """Category counts and object sizes, needed for the dataset slide."""
    categories, subclasses, sizes = [], [], []
    for image_id in image_ids:
        # Names look like COD10K-CAM-1-Aquatic-1-BatFish-3: parts[3] = category, parts[5] = sub-class.
        parts = image_id.split("-")
        categories.append(parts[3] if len(parts) > 5 else "unknown")
        subclasses.append(parts[5] if len(parts) > 5 else "unknown")
        _, mask = load_pair(data_dir, image_id)
        sizes.append(float(mask.mean()))  # object area as a fraction of the image
    return {"image_id": list(image_ids), "category": categories, "subclass": subclasses, "object_size": sizes}
