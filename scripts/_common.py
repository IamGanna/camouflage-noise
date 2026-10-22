"""Shared CLI helpers for the run_* scripts."""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `import src.x` works when run as a script


def parse_args(description: str) -> tuple[argparse.Namespace, dict]:
    """Every script takes --config and --n (use --n 5 for a smoke test)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n", type=int, default=None, help="override n_images")
    args = parser.parse_args()
    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    if args.n is not None:
        cfg["n_images"] = args.n
    return args, cfg
