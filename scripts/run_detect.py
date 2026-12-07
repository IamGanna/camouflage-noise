"""Run SINet-V2 and save 16-bit score maps in results/pred/<method>/<image_id>.png."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from _common import ROOT, parse_args
from src.data import list_images, select_subset
from src.detect import load_model, predict


def save_prediction(path: Path, scores: np.ndarray) -> None:
    """Save scores without thresholding and replace the destination after a successful write."""
    if not (0 <= scores.min() and scores.max() <= 1):
        raise ValueError(f"Prediction scores must be finite and in [0, 1]: {path}")
    # Use float64 so rounding preserves the two sides of the 0.5 cutoff.
    encoded = np.rint(scores.astype(np.float64) * 65535).astype(np.uint16)

    temporary_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=".pred-", suffix=".png", delete=False) as temp:
            temporary_path = Path(temp.name)
        if not cv2.imwrite(str(temporary_path), encoded):
            raise OSError("OpenCV did not save the PNG.")
        temporary_path.replace(path)
    except (OSError, cv2.error) as error:
        raise OSError(f"Could not save prediction: {path} ({error})") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    _, cfg = parse_args(__doc__)
    paths = cfg["paths"]
    data_dir = ROOT / paths["data_dir"]
    results_dir = ROOT / paths["results_dir"]
    n_images = cfg["n_images"]
    methods = list(dict.fromkeys(cfg["methods"]))
    gatys_limit = cfg["gatys"]["n_images"] if "gatys" in methods else 0

    if n_images < 1:
        raise ValueError("The number of images (--n or n_images) must be positive.")
    image_ids = select_subset(list_images(str(data_dir)), n_images)
    if not image_ids:
        raise FileNotFoundError(f"No paired COD10K test images and masks found in {data_dir}")

    inputs = []
    for index, image_id in enumerate(image_ids):
        for method in methods:
            if method == "gatys" and index >= gatys_limit:
                continue
            source = results_dir / method / f"{image_id}.png"
            if not source.is_file():
                raise FileNotFoundError(f"Missing generated image for {method}/{image_id}: {source}")
            inputs.append((method, image_id, source))
    if not inputs:
        raise ValueError("No generated images are selected. Check methods and the Gatys limit.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(
        str(ROOT / paths["sinet_repo"]), str(ROOT / paths["sinet_weights"]), device=device
    )
    completed = dict.fromkeys(methods, 0)
    for method, image_id, source in inputs:
        read_error = f"Could not read generated image for {method}/{image_id}: {source}"
        try:
            bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError(read_error) from error
        if bgr is None:
            raise ValueError(read_error)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        scores = predict(model, image, cfg["image_size"])
        destination = results_dir / "pred" / method / f"{image_id}.png"
        save_prediction(destination, scores)
        completed[method] += 1

    print(f"Saved {sum(completed.values())} prediction maps on {device} to {results_dir / 'pred'}")
    for method, count in completed.items():
        print(f"  {method}: {count}")


if __name__ == "__main__":
    main()
