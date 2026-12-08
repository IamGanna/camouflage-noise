"""Render the project figures as 300 dpi PNGs."""
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import fmean

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


METHOD_COLORS = {
    "original": "#4d4d4d",
    "random": "#1f77b4",
    "spectral": "#2ca02c",
    "gatys": "#d62728",
}
METRICS = {
    "iou": "IoU", "f_measure": "F-measure", "mae": "MAE",
    "s_measure": "S-measure", "e_measure": "E-measure",
}
COUNTS = ("TN", "FP", "FN", "TP")  # Actual rows, predicted columns.
OVERLAY_COLOR = "#ffd64d"
INK = "#202a36"


def read_evaluation(path: Path, expected_pairs: list[tuple[str, str]]) -> dict:
    """Read the requested rows, allowing a five-image plot from a full results CSV."""
    expected = set(expected_pairs)
    required = {"method", "image_id", "generation_seconds", *METRICS, *COUNTS}
    seen, records = set(), {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing evaluation columns in {path}")
        for row in reader:
            pair = row["method"], row["image_id"]
            if pair in seen:
                raise ValueError(f"Duplicate evaluation row for {pair[0]}/{pair[1]} in {path}")
            seen.add(pair)
            if pair not in expected:
                continue
            try:
                scores = {key: float(row[key]) for key in METRICS}
                counts = {key: int(row[key]) for key in COUNTS}
                seconds = float(row["generation_seconds"]) if row["generation_seconds"] else None
                if not all(math.isfinite(score) for score in scores.values()) or min(counts.values()) < 0:
                    raise ValueError
                if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
                    raise ValueError
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid evaluation values for {pair[0]}/{pair[1]} in {path}") from error
            records[pair] = {**scores, **counts, "generation_seconds": seconds}
    for method, image_id in expected_pairs:
        if (method, image_id) not in records:
            raise ValueError(f"Missing evaluation row for {method}/{image_id} in {path}")
    return records


def summarize(records: dict, methods: list[str], image_ids: list[str] | None = None) -> dict:
    """Compute per-image means and summed pixel counts for the selected records."""
    selection = set(image_ids) if image_ids is not None else None
    summary = {}
    for method in methods:
        rows = [row for (name, image_id), row in records.items()
                if name == method and (selection is None or image_id in selection)]
        if not rows:
            raise ValueError(f"No evaluation rows selected for {method}")
        times = [row["generation_seconds"] for row in rows if row["generation_seconds"] is not None]
        summary[method] = {
            "n": len(rows),
            "means": {key: fmean(row[key] for row in rows) for key in METRICS},
            "counts": np.array([sum(row[key] for row in rows) for key in COUNTS]).reshape(2, 2),
            "mean_seconds": fmean(times) if times and method != "original" else None,
            "timed": len(times) if method != "original" else 0,
        }
    return summary


def overlay(image: np.ndarray, region: np.ndarray, color: str = OVERLAY_COLOR) -> np.ndarray:
    """Tint just the selected pixels in an RGB image in [0, 1]."""
    output = image.copy()
    output[region] = 0.6 * image[region] + 0.4 * np.array(to_rgb(color))
    return output


def _save(fig, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    finally:
        plt.close(fig)


def _chart_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.23)


def _image(ax, image, title, **style) -> None:
    ax.imshow(image, interpolation="nearest", **style)
    ax.set_title(title, fontsize=11, color=INK)
    ax.set_axis_off()


def _table(title, headings, rows, out_path, *, width, row_colors=None, note=None) -> None:
    fig, ax = plt.subplots(figsize=(width, 1.25 + 0.33 * len(rows)), layout="constrained")
    ax.set_axis_off()
    ax.set_title(title, fontsize=16, fontweight="bold", color=INK)
    table = ax.table(cellText=rows, colLabels=headings, cellLoc="center", bbox=(0, 0.16, 1, 0.77))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e5edf3" if row == 0 else ("#f3f6f8" if row % 2 else "#ffffff"))
        if row == 0 or (column == 0 and row_colors):
            cell.get_text().set_weight("bold")
            cell.get_text().set_color(row_colors[row - 1] if row else INK)
    if note:
        ax.text(0, 0.03, note, fontsize=9, transform=ax.transAxes, color=INK, va="bottom")
    _save(fig, out_path)


def dataset_figures(stats: dict, samples: dict, eligible_count: int, gatys_count: int | None, out_dir: Path) -> None:
    """Plot native photos and masks, selected subset statistics, and split usage."""
    n = len(stats["image_id"])
    fig, axes = plt.subplots(2, len(samples), figsize=(2.45 * len(samples), 5), squeeze=False, layout="constrained")
    for col, (category, (image, mask)) in enumerate(samples.items()):
        _image(axes[0, col], image, category)
        _image(axes[1, col], mask, "Reference mask", cmap="gray", vmin=0, vmax=1)
    fig.suptitle("COD10K sample photos and masks", fontsize=16, fontweight="bold", color=INK)
    _save(fig, out_dir / "dataset_samples.png")

    categories = Counter(stats["category"])
    labels = sorted(categories)
    values = [categories[label] for label in labels]
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    bars = ax.bar(labels, values, color="#426787")
    ax.bar_label(bars, padding=3)
    ax.set(title=f"COD10K categories in the selected subset (n = {n})", ylabel="Images")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(y=0.17)
    _chart_axis(ax)
    _save(fig, out_dir / "dataset_categories.png")

    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    ax.hist(np.array(stats["object_size"]) * 100, bins=np.linspace(0, 100, 21), color="#426787", edgecolor="white")
    ax.set(title=f"Reference mask sizes in the selected subset (n = {n})",
           xlabel="Image area occupied by the object (%)", ylabel="Images", xlim=(0, 100))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _chart_axis(ax)
    _save(fig, out_dir / "dataset_object_sizes.png")

    split = [("Training", "0"), ("Validation", "0"), ("Eligible test images", f"{eligible_count:,}"),
             ("Selected test images", f"{n:,}")]
    if gatys_count is not None:
        split.append(("Gatys test images", f"{gatys_count:,}"))
    _table("COD10K-v3 split used in this project", ["Split or subset", "Images"], split,
           out_dir / "dataset_split.png", width=6.4,
           note="Eligible test images have a camouflage label and a reference mask.")


def preprocessing_figure(steps: list[tuple], out_dir: Path) -> None:
    """Show the prepared images and masks in reading order."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.3), layout="constrained")
    for ax, (title, image, style) in zip(axes.flat, steps, strict=True):
        _image(ax, image, title, **style)
    fig.suptitle("Preprocessing a COD10K image", fontsize=17, fontweight="bold", color=INK)
    _save(fig, out_dir / "preprocessing.png")


def pipeline_figures(method: str, panels: list[tuple], out_dir: Path) -> None:
    """Show the real processing steps and one image followed through them."""
    stages = [("Input", "Photo + reference\nmask"), ("Prepare", "Resize, clean mask,\nsample background"),
              ("Generate", "Synthesize a\nbackground texture"), ("Paint", "Blend texture into\nthe object mask"),
              ("Detect", "Pretrained SINet-V2\noutputs scores"), ("Evaluate", "Compare scores with\nthe reference mask")]
    if method == "original":
        stages[1:4] = [("Prepare", "Resize photo"), ("Reference", "Keep the original\ncolors and texture"),
                       ("Detector input", "Use the resized\nRGB photo")]
    fig, ax = plt.subplots(figsize=(13, 2.3), layout="constrained")
    ax.set(xlim=(-0.5, 5.5), ylim=(0, 1))
    ax.set_axis_off()
    ax.set_title("Camouflage generation and evaluation", fontsize=17, fontweight="bold", color=INK)
    for x, (name, detail) in enumerate(stages):
        color = METHOD_COLORS[method] if x == 2 else "#426787"
        ax.text(x, 0.65, name, ha="center", va="center", color="white", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.55", "facecolor": color, "edgecolor": "none"})
        ax.text(x, 0.31, detail, ha="center", va="center", color=INK, fontsize=9.5)
        if x < len(stages) - 1:
            ax.annotate("", (x + 0.70, 0.65), (x + 0.31, 0.65), arrowprops={"arrowstyle": "->", "color": INK})
    _save(fig, out_dir / "pipeline_diagram.png")

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8), layout="constrained")
    for ax, (title, image, style) in zip(axes.flat, panels, strict=True):
        _image(ax, image, title, **style)
    fig.suptitle(f"Worked example using {method.capitalize()}", fontsize=17, fontweight="bold", color=INK)
    _save(fig, out_dir / "pipeline_example.png")


def comparison_table(summary: dict, out_dir: Path) -> None:
    rows = []
    for method, stats in summary.items():
        seconds = stats["mean_seconds"]
        timing = "—" if seconds is None else f'{seconds:.3f} ({stats["timed"]})'
        rows.append([method.capitalize(), stats["n"], *[f'{score:.3f}' for score in stats["means"].values()], timing])
    _table("Mean evaluation metrics over each method’s available images",
           ["Method", "Images", *METRICS.values(), "Seconds (timed n)"], rows,
           out_dir / "comparison_table.png", width=12.8, row_colors=list(map(METHOD_COLORS.get, summary)),
           note="Generation time is averaged over rows with a timing. Use the matched-image charts to compare methods.")


def metric_bar_chart(summary: dict, out_dir: Path) -> None:
    methods = list(summary)
    n = summary[methods[0]]["n"]
    colors = [METHOD_COLORS[method] for method in methods]
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.0), layout="constrained")
    for ax, (key, label) in zip(axes.flat, METRICS.items()):
        values = [summary[method]["means"][key] for method in methods]
        bars = ax.bar(range(len(methods)), values, color=colors)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_xticks(range(len(methods)), [method.capitalize() for method in methods], fontsize=9)
        ax.set(title=label, ylim=(min(0, min(values) * 1.15), max(1, max(values) * 1.17)))
        _chart_axis(ax)
    legend = axes.flat[-1]
    legend.set_axis_off()
    legend.text(0.03, 0.62, "Better camouflage", fontsize=12, fontweight="bold", transform=legend.transAxes)
    legend.text(0.03, 0.36, "Lower IoU, F-, S-, and E-measure\nHigher MAE", fontsize=11, transform=legend.transAxes)
    fig.suptitle(f"Detection metrics on the same {n:,} images per method", fontsize=17, fontweight="bold", color=INK)
    _save(fig, out_dir / "metric_comparison.png")


def confusion_matrices(summary: dict, out_dir: Path) -> None:
    for method, stats in summary.items():
        matrix = stats["counts"]
        totals = matrix.sum(axis=1, keepdims=True)
        fractions = np.divide(matrix, totals, out=np.zeros((2, 2)), where=totals != 0)
        fig, ax = plt.subplots(figsize=(5.5, 4.85), layout="constrained")
        cmap = LinearSegmentedColormap.from_list(method, ["#ffffff", METHOD_COLORS[method]])
        ax.imshow(fractions, vmin=0, vmax=1, cmap=cmap)
        ax.set_xticks([0, 1], ["Background", "Object"])
        ax.set_yticks([0, 1], ["Background", "Object"])
        ax.set(xlabel="Predicted label", ylabel="Reference label")
        ax.set_title(f'{method.capitalize()} · {stats["n"]:,} matched images', color=METHOD_COLORS[method], fontweight="bold")
        for row, col in np.ndindex(2, 2):
            count, fraction = matrix[row, col], fractions[row, col]
            rate = f"{fraction:.1%} of row" if totals[row, 0] else "—"
            ax.text(col, row, f"{count:,}\n{rate}", ha="center", va="center", fontsize=11,
                    color="white" if fraction > 0.73 else INK)
        _save(fig, out_dir / f"confusion_{method}.png")


def case_grids(cases: list[tuple], methods: list[str], threshold: float, out_path: Path, title: str) -> None:
    """Draw one row per chosen image, with the same framing and cutoff for every method."""
    fig, axes = plt.subplots(len(cases), len(methods), figsize=(3.0 * len(methods), 2.9 * len(cases) + 0.8),
                             squeeze=False, layout="constrained")
    for row, (image_id, visuals) in enumerate(cases):
        for col, (method, (image, prediction, iou)) in enumerate(zip(methods, visuals, strict=True)):
            ax = axes[row, col]
            _image(ax, overlay(image, prediction), f"{method.capitalize()} · IoU {iou:.3f}")
            ax.title.set_color(METHOD_COLORS[method])
            if col == 0:
                ax.text(0, -0.09, image_id.removeprefix("COD10K-CAM-"), transform=ax.transAxes, fontsize=9, color=INK)
    fig.suptitle(title, fontsize=17, fontweight="bold", color=INK)
    fig.legend(handles=[Patch(color=OVERLAY_COLOR, label=f"SINet-V2 object prediction (score ≥ {threshold:g})")],
               loc="outside lower center", frameon=False)
    _save(fig, out_path)
