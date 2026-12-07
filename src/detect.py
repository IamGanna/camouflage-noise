"""Wrapper around the official pretrained SINet-V2 (inference only, no training)."""
import sys
from pathlib import Path

import numpy as np


def load_model(repo_dir: str, weights_path: str, device: str = "cuda"):
    """Load the official SINet-V2 checkpoint and prepare the model for prediction."""
    repo_path = Path(repo_dir).resolve()
    network_path = repo_path / "lib" / "Network_Res2Net_GRA_NCD.py"
    if not network_path.is_file():
        raise FileNotFoundError(f"SINet-V2 network file not found: {network_path}")
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"SINet-V2 checkpoint not found: {weights}")

    import torch

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use device="cpu" or select a GPU runtime.')

    sys.path.insert(0, str(repo_path))
    try:
        from lib import Network_Res2Net_GRA_NCD
    finally:
        sys.path.pop(0)

    if Path(Network_Res2Net_GRA_NCD.__file__).resolve() != network_path:
        raise ImportError(f"SINet-V2 was imported from a different checkout than {repo_path}")

    # The detector checkpoint also contains the backbone weights.
    model = Network_Res2Net_GRA_NCD.Network(imagenet_pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(target).eval()


def predict(model, image: np.ndarray, size: int = 352) -> np.ndarray:
    """Return a size-by-size float32 score map in [0, 1] for a float RGB image."""
    import torch
    from torch.nn import functional as nn_functional
    from torchvision.transforms import functional as transforms

    # Match the official PIL resize and ImageNet normalization.
    rgb = np.rint(image * 255).astype(np.uint8)
    resized = transforms.resize(transforms.to_pil_image(rgb), [size, size])
    normalized = transforms.normalize(
        transforms.to_tensor(resized),
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    batch = normalized.unsqueeze(0).to(next(model.parameters()).device)

    with torch.inference_mode():
        logits = model(batch)[-1]
        logits = nn_functional.interpolate(
            logits, size=(size, size), mode="bilinear", align_corners=False
        )
        return logits[0, 0].float().sigmoid().cpu().numpy()
