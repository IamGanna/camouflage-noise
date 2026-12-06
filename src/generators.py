"""Texture generators. All share one signature and return an HxWx3 float32 Lab texture."""
import numpy as np


def _background_mask(mask: np.ndarray, bg_ring: np.ndarray) -> np.ndarray:
    """Return a boolean mask of background pixels, falling back safely if bg_ring is empty."""
    bg_mask = bg_ring > 0
    if np.any(bg_mask):
        return bg_mask
    non_object = ~(mask > 0)
    if np.any(non_object):
        return non_object
    return np.ones(mask.shape, dtype=bool)


def _match_histogram(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Remap source pixel values so their distribution matches reference."""
    if np.ptp(source) < 1e-12:
        return np.full(source.shape, float(np.mean(reference)), dtype=np.float32)
    src_vals, inverse_idx, src_counts = np.unique(
        source.ravel(), return_inverse=True, return_counts=True
    )
    ref_vals, ref_counts = np.unique(reference.ravel(), return_counts=True)
    src_cdf = np.cumsum(src_counts).astype(np.float64) / source.size
    ref_cdf = np.cumsum(ref_counts).astype(np.float64) / reference.size
    matched_vals = np.interp(src_cdf, ref_cdf, ref_vals)
    return matched_vals[inverse_idx].reshape(source.shape).astype(np.float32)


def generate_random(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray:
    """Baseline: Gaussian noise with the background's per-channel Lab mean/std."""
    bg_mask = _background_mask(mask, bg_ring)
    bg_pixels = image_lab[bg_mask]
    mean = bg_pixels.mean(axis=0)
    std = bg_pixels.std(axis=0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean, scale=std, size=image_lab.shape)
    return noise.astype(np.float32)


def generate_spectral(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray:
    """Random-phase noise (Galerne et al. 2011): keep FFT amplitude, randomize phase, then histogram-match."""
    h, w, channels = image_lab.shape
    bg_mask = _background_mask(mask, bg_ring)
    window = np.outer(np.hanning(h), np.hanning(w))

    # One Hermitian-symmetric random phase, ADDED to each channel's own phase (Galerne et al. 2011).
    # Adding (not replacing) keeps the phase differences between L, a, b, so colours stay right,
    # and Hermitian symmetry keeps the output real.
    rng = np.random.default_rng(seed)
    white_noise = rng.normal(size=(h, w))
    random_phase = np.exp(1j * np.angle(np.fft.fft2(white_noise)))

    output = np.empty((h, w, channels), dtype=np.float32)
    for c in range(channels):
        channel = image_lab[:, :, c].astype(np.float64)
        bg_vals = channel[bg_mask]
        bg_mean = float(np.mean(bg_vals))

        # Fill non-background pixels with the background mean so subtracting it
        # sets them to 0, reducing artificial jumps before windowing.
        centered = np.where(bg_mask, channel - bg_mean, 0.0)
        spectrum = np.fft.fft2(centered * window)

        # Multiplying by a unit-size phase keeps the amplitude and shifts the phase.
        synthesized = np.fft.ifft2(spectrum * random_phase).real + bg_mean
        output[:, :, c] = _match_histogram(synthesized, bg_vals)

    return output


# Cache frozen VGG-19 feature extractors per device so 200-image runs load weights once.
_VGG_CACHE: dict[str, tuple] = {}
# Post-ReLU indices for conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 in torchvision VGG-19.
_GATYS_LAYERS = {1, 6, 11, 20, 29}


def _get_vgg19_features(device):
    """Load frozen VGG-19 layers up to relu5_1 with AvgPool2d for smooth texture gradients."""
    key = str(device)
    if key in _VGG_CACHE:
        return _VGG_CACHE[key]

    import torch
    import torch.nn as nn
    from torchvision.models import VGG19_Weights, vgg19

    # Keep cuDNN deterministic so fixed seeds give bit-exact reproducible results on GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    backbone = vgg19(weights=VGG19_Weights.DEFAULT).features[:30]
    layers = []
    for layer in backbone:
        # Gatys et al. 2015 replace max pooling with average pooling to improve gradient flow.
        if isinstance(layer, nn.MaxPool2d):
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
        else:
            layers.append(layer)
    model = nn.Sequential(*layers).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    _VGG_CACHE[key] = (model, mean, std)
    return model, mean, std


def _extract_gram_targets(model, x, bg_mask_t=None):
    """Extract normalized Gram matrices at the Gatys texture layers."""
    import torch.nn.functional as F

    grams = []
    feat = x
    for idx, layer in enumerate(model):
        feat = layer(feat)
        if idx not in _GATYS_LAYERS:
            continue
        _, c, h_l, w_l = feat.shape
        if bg_mask_t is not None:
            # Downsample background ring to the feature map size so only background pixels drive the texture.
            mask_l = F.interpolate(bg_mask_t, size=(h_l, w_l), mode="area")
            active = (mask_l > 0.25).to(feat.dtype)
            if active.sum() < 1:
                active = (mask_l > 0).to(feat.dtype)
            if active.sum() < 1:
                active = active.new_ones(mask_l.shape)
            flat = (feat * active).view(c, h_l * w_l)
            denom = c * active.sum()
        else:
            flat = feat.view(c, h_l * w_l)
            denom = c * h_l * w_l
        grams.append((flat @ flat.t()) / denom)
    return grams


def generate_gatys(
    image_lab: np.ndarray,
    mask: np.ndarray,
    bg_ring: np.ndarray,
    seed: int,
    size: int = 256,
    steps: int = 300,
) -> np.ndarray:
    """Gatys et al. 2015: optimize noise so its VGG-19 Gram matrices match the background's."""
    import torch
    import torch.nn.functional as F
    from skimage.color import lab2rgb, rgb2lab

    orig_h, orig_w = image_lab.shape[:2]
    bg_mask = _background_mask(mask, bg_ring)

    # Clip Lab values before RGB conversion so out-of-gamut inputs do not create artifacts.
    clipped_lab = image_lab.astype(np.float64).copy()
    clipped_lab[:, :, 0] = np.clip(clipped_lab[:, :, 0], 0.0, 100.0)
    clipped_lab[:, :, 1:] = np.clip(clipped_lab[:, :, 1:], -128.0, 127.0)
    rgb = np.clip(lab2rgb(clipped_lab), 0.0, 1.0).astype(np.float32)

    # Fill non-background pixels with the background mean colour to soften the ring border.
    bg_rgb = rgb[bg_mask]
    bg_mean_rgb = bg_rgb.mean(axis=0)
    bg_std_rgb = np.maximum(bg_rgb.std(axis=0), 0.05)
    target_rgb = np.where(bg_mask[:, :, None], rgb, bg_mean_rgb[None, None, :])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, norm_mean, norm_std = _get_vgg19_features(device)

    target_t = torch.from_numpy(target_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    target_t = F.interpolate(target_t, size=(size, size), mode="bilinear", align_corners=False)

    bg_mask_t = torch.from_numpy(bg_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    bg_mask_t = F.interpolate(bg_mask_t, size=(size, size), mode="nearest")

    with torch.no_grad():
        target_grams = _extract_gram_targets(model, (target_t - norm_mean) / norm_std, bg_mask_t)

    # Initialize synthesized image near the background colour distribution for faster convergence.
    rng = np.random.default_rng(seed)
    init_np = rng.normal(loc=bg_mean_rgb, scale=bg_std_rgb, size=(size, size, 3)).astype(np.float32)
    init_np = np.clip(init_np, 0.0, 1.0)
    synth = torch.from_numpy(init_np).permute(2, 0, 1).unsqueeze(0).to(device).requires_grad_(True)

    optimizer = torch.optim.Adam([synth], lr=0.04)
    for _ in range(steps):
        optimizer.zero_grad()
        synth_grams = _extract_gram_targets(model, (synth - norm_mean) / norm_std)
        loss = sum(F.mse_loss(g_s, g_t) for g_s, g_t in zip(synth_grams, target_grams))
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            synth.clamp_(0.0, 1.0)

    with torch.no_grad():
        out_rgb = F.interpolate(synth, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        out_rgb_np = out_rgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()

    return rgb2lab(out_rgb_np).astype(np.float32)


# 'original' is not here: it is the unmodified image, handled in run_generate.py.
GENERATORS = {
    "random": generate_random,
    "spectral": generate_spectral,
    "gatys": generate_gatys,
}
