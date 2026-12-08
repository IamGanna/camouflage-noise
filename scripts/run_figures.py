"""Render slide figures from saved generation, detection, and evaluation outputs."""
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT, parse_args
from run_eval import load_prediction
from src import figures
from src.data import dataset_stats, list_images, load_pair, select_subset
from src.generators import generate_random, generate_spectral
from src.metrics import confusion
from src.preprocess import background_ring, clean_mask, hann_window, lab_to_rgb, resize, rgb_to_lab


def figure_settings(cfg: dict) -> tuple[list[str], int, float]:
    methods = list(dict.fromkeys(cfg["methods"]))
    gatys_limit = cfg["gatys"]["n_images"] if "gatys" in methods else 0
    if "gatys" in methods and gatys_limit <= 0:
        methods.remove("gatys")
    if not methods or any(method not in figures.METHOD_COLORS for method in methods):
        raise ValueError("Select one or more supported methods in the configuration.")
    threshold = float(cfg["eval"]["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("The evaluation threshold must be between 0 and 1.")
    return methods, gatys_limit, threshold


def load_visual(results_dir: Path, method: str, image_id: str, size: int, mask: np.ndarray):
    path = results_dir / method / f"{image_id}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Missing generated image: {path}")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[:2] != (size, size):
        raise ValueError(f"Could not read a {size} x {size} generated image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    height, width = mask.shape
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    scores = load_prediction(results_dir / "pred" / method / f"{image_id}.png", size, mask.shape)
    return rgb, scores


def checked_overlay(scores, reference, threshold, record, method, image_id) -> np.ndarray:
    prediction = scores >= threshold
    counts = confusion(prediction, reference.astype(bool))
    if any(count != record[key] for key, count in counts.items()):
        raise ValueError(f"Overlay for {method}/{image_id} does not match evaluation. "
                         "Use the same config and predictions, or rerun scripts/run_eval.py.")
    return prediction


def render_cases(cfg: dict, image_ids: list[str], out_path: str | Path, *, title: str) -> None:
    """Render explicitly chosen cases in order once Step 19 supplies their image IDs."""
    if not image_ids or len(set(image_ids)) != len(image_ids):
        raise ValueError("Provide one or more distinct image IDs for a case grid.")
    data_dir = ROOT / cfg["paths"]["data_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    methods, _, threshold = figure_settings(cfg)
    pairs = [(method, image_id) for image_id in image_ids for method in methods]
    records = figures.read_evaluation(results_dir / "results.csv", pairs)
    cases = []
    for image_id in image_ids:
        _, mask = load_pair(str(data_dir), image_id)
        panels = []
        for method in methods:
            result, scores = load_visual(results_dir, method, image_id, cfg["image_size"], mask)
            record = records[method, image_id]
            prediction = checked_overlay(scores, mask, threshold, record, method, image_id)
            panels.append((result, prediction, record["iou"]))
        cases.append((image_id, panels))
    figures.case_grids(cases, methods, threshold, Path(out_path), title)


def example_figures(cfg: dict, data_dir: Path, results_dir: Path, image_id: str,
                    method: str, record: dict, threshold: float, out_dir: Path) -> None:
    size = cfg["image_size"]
    source, gt = load_pair(str(data_dir), image_id)
    image, mask = resize(source, gt, size)
    cleaned = clean_mask(mask)
    image_lab = rgb_to_lab(image)
    ring = background_ring(cleaned).astype(bool)
    ring_image = figures.overlay(image, ring, color="#29bee7")
    lightness = image_lab[..., 0]
    centered = np.where(ring, lightness - lightness[ring].mean(), 0.0) if ring.any() else np.zeros_like(lightness)
    limit = max(float(np.abs(centered).max()), 1e-8)
    binary_style = {"cmap": "gray", "vmin": 0, "vmax": 1}
    window_style = {"cmap": "coolwarm", "vmin": -limit, "vmax": limit}
    prepared = [
        ("Original photo", source, {}), (f"Resized to {size} × {size}", image, {}),
        ("Mask before cleaning", mask, binary_style), ("Mask after cleaning", cleaned, binary_style),
        ("Lab lightness", lightness, {"cmap": "gray", "vmin": 0, "vmax": 100}),
        ("Background ring", ring_image, {}), ("Ring lightness before Hann", centered, window_style),
        ("Ring lightness after Hann", centered * hann_window(size, size), window_style),
    ]

    result, scores = load_visual(results_dir, method, image_id, size, gt)
    generators = {"random": generate_random, "spectral": generate_spectral}
    if method in generators:
        # The worked example uses the first selected image, whose generation seed is zero.
        texture = lab_to_rgb(generators[method](image_lab, cleaned, ring, seed=0))
        texture_title = "Generated texture"
    else:
        texture = result if method == "original" else np.where(gt[..., None].astype(bool), result, 0)
        texture_title = "Original reference" if method == "original" else "Painted Gatys object detail"
    prediction = checked_overlay(scores, gt, threshold, record, method, image_id)
    panels = [
        ("Input + reference mask", figures.overlay(source, gt.astype(bool)), {}),
        ("Sampled background", ring_image, {}), (texture_title, texture, {}),
        ("Saved method image", result, {}),
        ("SINet-V2 scores (0 to 1)", scores, {"cmap": "viridis", "vmin": 0, "vmax": 1}),
        (f"Score ≥ {threshold:g} · IoU {record['iou']:.3f}", figures.overlay(result, prediction), {}),
    ]
    figures.preprocessing_figure(prepared, out_dir)
    figures.pipeline_figures(method, panels, out_dir)


def main() -> None:
    _, cfg = parse_args(__doc__)
    data_dir = ROOT / cfg["paths"]["data_dir"]
    results_dir = ROOT / cfg["paths"]["results_dir"]
    n_images = cfg["n_images"]
    methods, gatys_limit, threshold = figure_settings(cfg)
    if n_images < 1:
        raise ValueError("The number of images (--n or n_images) must be positive.")

    all_ids = list_images(str(data_dir))
    image_ids = select_subset(all_ids, n_images)
    if not image_ids:
        raise FileNotFoundError(f"No paired COD10K test images and masks found in {data_dir}")
    pairs = [(method, image_id) for index, image_id in enumerate(image_ids) for method in methods
             if method != "gatys" or index < gatys_limit]
    records = figures.read_evaluation(results_dir / "results.csv", pairs)
    matched_ids = [image_id for image_id in image_ids if all((method, image_id) in records for method in methods)]
    full = figures.summarize(records, methods)
    matched = figures.summarize(records, methods, matched_ids)

    stats = dataset_stats(str(data_dir), image_ids)
    sample_ids = {}
    for category, image_id in zip(stats["category"], image_ids, strict=True):
        sample_ids.setdefault(category, image_id)
    samples = {category: load_pair(str(data_dir), sample_ids[category]) for category in sorted(sample_ids)}
    example_method = next(method for method in ("spectral", "random", "gatys", "original") if method in methods)
    example_id = matched_ids[0]
    out_dir = results_dir / "figures"
    example_figures(cfg, data_dir, results_dir, example_id, example_method,
                    records[example_method, example_id], threshold, out_dir)
    gatys_count = full["gatys"]["n"] if "gatys" in full else None
    figures.dataset_figures(stats, samples, len(all_ids), gatys_count, out_dir)
    figures.comparison_table(full, out_dir)
    figures.metric_bar_chart(matched, out_dir)
    figures.confusion_matrices(matched, out_dir)
    print(f"Saved figures to {out_dir} using {len(matched_ids)} matched images per method.")


if __name__ == "__main__":
    main()
