"""data -> preprocess -> generate -> paint. Saves results/<method>/<image_id>.png."""
import csv
import time

import cv2
import numpy as np

from _common import ROOT, parse_args
from src.data import list_images, load_pair, select_subset
from src.generators import GENERATORS
from src.paint import paint
from src.preprocess import background_ring, clean_mask, lab_to_rgb, resize, rgb_to_lab


def save_rgb(path, image: np.ndarray) -> None:
    """Save a float RGB image in [0, 1] as an 8-bit PNG (OpenCV wants BGR)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor((image * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))


def main():
    args, cfg = parse_args(__doc__)
    data_dir = ROOT / cfg["paths"]["data_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    gatys_cfg = cfg["gatys"]

    image_ids = select_subset(list_images(str(data_dir)), cfg["n_images"])
    print(f"{len(image_ids)} images, methods: {cfg['methods']}")

    # Append mode: a resumed run keeps the times from earlier runs.
    runtime_path = results_dir / "runtime.csv"
    results_dir.mkdir(parents=True, exist_ok=True)
    new_file = not runtime_path.exists()
    with open(runtime_path, "a", newline="") as f:
        runtime_log = csv.writer(f)
        if new_file:
            runtime_log.writerow(["method", "image_id", "seconds"])

        for index, image_id in enumerate(image_ids):
            seed = index  # fixed seed per image, so every run gives the same result
            prepared = None  # preprocess lazily: skip all work if every output already exists

            for method in cfg["methods"]:
                if method == "gatys" and index >= gatys_cfg["n_images"]:
                    continue  # gatys is slow, so it only runs on the first gatys.n_images images
                out_path = results_dir / method / f"{image_id}.png"
                if out_path.exists():
                    continue  # already done in an earlier run (e.g. before a Colab disconnect)

                if prepared is None:
                    image, mask = load_pair(str(data_dir), image_id)
                    image, mask = resize(image, mask, cfg["image_size"])
                    mask = clean_mask(mask)
                    image_lab = rgb_to_lab(image)
                    prepared = (image, mask, image_lab, background_ring(mask))
                image, mask, image_lab, ring = prepared

                if method == "original":
                    save_rgb(out_path, image)
                    continue

                start = time.perf_counter()
                if method == "gatys":
                    texture = GENERATORS[method](image_lab, mask, ring, seed,
                                                 size=gatys_cfg["size"], steps=gatys_cfg["steps"])
                else:
                    texture = GENERATORS[method](image_lab, mask, ring, seed)
                result = lab_to_rgb(paint(image_lab, texture, mask, cfg["paint"]["feather_px"]))
                seconds = time.perf_counter() - start

                save_rgb(out_path, result)  # save right away so a disconnect loses nothing
                runtime_log.writerow([method, image_id, f"{seconds:.4f}"])
                f.flush()

            print(f"[{index + 1}/{len(image_ids)}] {image_id}")


if __name__ == "__main__":
    main()
