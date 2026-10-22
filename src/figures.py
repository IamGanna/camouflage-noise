"""Every figure used in the slides. Saved to results/figures/ at 300 dpi."""

# One fixed colour per method so every chart matches.
METHOD_COLORS = {
    "original": "#4d4d4d",
    "random": "#1f77b4",
    "spectral": "#2ca02c",
    "gatys": "#d62728",
}


def dataset_figures(stats: dict, out_dir: str) -> None:
    """Sample grid, category bar chart, object-size histogram (rubric item 1)."""
    raise NotImplementedError


def preprocessing_figure(steps: dict, out_dir: str) -> None:
    """Before/after for each preprocessing step on one example image (rubric item 3)."""
    raise NotImplementedError


def metric_bar_chart(results_csv: str, out_dir: str) -> None:
    """Mean of each metric per method (rubric item 5)."""
    raise NotImplementedError


def confusion_matrices(results_csv: str, out_dir: str) -> None:
    """One pixel-level confusion matrix per method (rubric item 5)."""
    raise NotImplementedError


def case_grids(results_dir: str, image_ids: list[str], out_path: str) -> None:
    """original | random | spectral | gatys, each with the SINet overlay (rubric item 6)."""
    raise NotImplementedError
