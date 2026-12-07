"""Score the selected predictions at reference-mask resolution and write results.csv."""
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from _common import ROOT, parse_args
from src import metrics
from src.data import list_images, load_pair, select_subset


RESULT_COLUMNS = (
    "method", "image_id", "iou", "f_measure", "mae", "s_measure", "e_measure",
    "TP", "FP", "FN", "TN", "generation_seconds",
)


def load_prediction(path: Path, image_size: int, mask_shape: tuple[int, int]) -> np.ndarray:
    """Decode the Step 12 PNG and align its scores to the original reference mask."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing prediction: {path}")
    try:
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ValueError(f"Could not read prediction: {path}") from error
    if encoded is None:
        raise ValueError(f"Could not read prediction: {path}")
    if encoded.dtype != np.uint16 or encoded.shape != (image_size, image_size):
        raise ValueError(f"Expected a single-channel {image_size} x {image_size} uint16 prediction: {path}")

    scores = encoded.astype(np.float64) / 65535
    if scores.shape == mask_shape:
        return scores
    height, width = mask_shape
    resized = cv2.resize(scores, (width, height), interpolation=cv2.INTER_LINEAR)
    # Interpolation can round a few scores just outside the valid range.
    return np.clip(resized, 0.0, 1.0)


def load_generation_times(path: Path) -> dict[tuple[str, str], float]:
    """Index the latest valid generation time for each method and image."""
    times = {}
    try:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as source:
            for row in csv.DictReader(source, strict=True):
                try:
                    seconds = float(row.get("seconds"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(seconds) and seconds >= 0 and row.get("method") and row.get("image_id"):
                    times[row["method"], row["image_id"]] = seconds
    except FileNotFoundError:
        pass
    except (OSError, csv.Error) as error:
        print(f"Could not finish reading generation times from {path} ({error}).")
    return times


def save_results(path: Path, rows: list[dict]) -> None:
    """Replace the final CSV only after writing the complete table."""
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=".results-", suffix=".csv", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)
    except (OSError, csv.Error) as error:
        raise OSError(f"Could not save evaluation results: {path} ({error})") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    _, cfg = parse_args(__doc__)
    data_dir = ROOT / cfg["paths"]["data_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    n_images = cfg["n_images"]
    methods = list(dict.fromkeys(cfg["methods"]))
    gatys_limit = cfg["gatys"]["n_images"] if "gatys" in methods else 0
    threshold = float(cfg["eval"]["threshold"])
    if n_images < 1:
        raise ValueError("The number of images (--n or n_images) must be positive.")
    if not 0 <= threshold <= 1:
        raise ValueError("The evaluation threshold must be between 0 and 1.")
    image_ids = select_subset(list_images(str(data_dir)), n_images)
    if not image_ids:
        raise FileNotFoundError(f"No paired COD10K test images and masks found in {data_dir}")

    times = load_generation_times(results_dir / "runtime.csv") if any(m != "original" for m in methods) else {}
    rows = []
    counts = dict.fromkeys(methods, 0)
    missing_times = 0
    for index, image_id in enumerate(image_ids):
        active_methods = [method for method in methods if method != "gatys" or index < gatys_limit]
        if not active_methods:
            continue
        _, mask = load_pair(str(data_dir), image_id)
        gt = mask.astype(bool)
        for method in active_methods:
            path = results_dir / "pred" / method / f"{image_id}.png"
            scores = load_prediction(path, cfg["image_size"], gt.shape)
            binary = scores >= threshold
            generation_seconds = None if method == "original" else times.get((method, image_id))
            if method != "original" and generation_seconds is None:
                missing_times += 1
            rows.append({
                "method": method,
                "image_id": image_id,
                "iou": metrics.iou(binary, gt),
                "f_measure": metrics.f_measure(binary, gt),
                "mae": metrics.mae(scores, gt),
                "s_measure": metrics.s_measure(scores, gt),
                "e_measure": metrics.e_measure(scores, gt),
                **metrics.confusion(binary, gt),
                "generation_seconds": generation_seconds,
            })
            counts[method] += 1

    if not rows:
        raise ValueError("No predictions are selected. Check methods and the Gatys limit.")
    destination = results_dir / "results.csv"
    save_results(destination, rows)
    print(f"Saved {len(rows)} evaluation rows to {destination}")
    for method, count in counts.items():
        print(f"  {method}: {count}")
    if missing_times:
        print(f"Missing or invalid generation time for {missing_times} generated rows.")


if __name__ == "__main__":
    main()
