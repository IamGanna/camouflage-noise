# Experiment Log

Record of runs, smoke tests, and design decisions for "Can Noise Hide Objects from AI?".

## Decisions

- **Spectral generator (Step 9):** Share one Hermitian-symmetric random phase across all three Lab channels (`L`, `a`, `b`) per Galerne et al. (2011) so cross-channel colour-luminance correlation is preserved. Non-`bg_ring` pixels are filled with the background channel mean before applying the 2D Hann window and FFT, then histogram-matched back to `bg_ring`.
- **Gatys generator (Step 14):** Use frozen pretrained `torchvision` VGG-19 up to `relu5_1` with `AvgPool2d` in place of `MaxPool2d` (Gatys et al. 2015), masked target Gram matrices computed over `bg_ring`, and `Adam` optimization (`lr=0.04`, `256x256`, `300` steps) with `[0, 1]` RGB clamping and background-mean/std noise initialization. Enable `torch.backends.cudnn.deterministic = True` and `benchmark = False` so fixed seeds produce exact reproducible outputs on CUDA.

## Runs

### 2026-12-05 — Step 9 smoke test (synthetic 352x352 Lab scenes)
- **Code:** `src/generators.py` (`generate_random`, `generate_spectral`)
- **Environment:** Local CPU, Python 3.11.9, NumPy 2.1.3
- **Result:** Passed all checks (reproducible per `seed`, `float32`, no NaN/Inf, edge cases pass).
  - `generate_random`: `273.48 ms` on first call; output mean/std closely matched background ring.
  - `generate_spectral`: `116.14 ms`; captured `0.8464` of target background frequency energy (background = `0.9444`, `random` = `0.0066`). High-frequency axis-cross edge artifact fraction dropped from `0.04700` (without Hann window) to `0.00048` (with Hann window).

### 2026-12-05 — Step 14 smoke test (5 synthetic 352x352 Lab scenes)
- **Code:** `src/generators.py` (`generate_gatys`)
- **Environment:** `.venv` Python 3.11.9, PyTorch `2.14.1+cu126`, CUDA GPU `NVIDIA GeForce GTX 1060 6GB`
- **Result:** Passed all checks on 5 diverse textured scenes (`float32`, finite, reproducible with `seed`, Lab means matched `bg_ring` within `< 0.8` unit without object colour leakage).
  - Image 0 (including VGG-19 model load): `12.79 s`
  - Images 1–4 (steady-state): `9.28 s`, `9.29 s`, `9.28 s`, `9.29 s` (mean `9.29 s` per image)
  - Estimated runtime for 200 images (Step 16) on GTX 1060 6GB: ~`31.0 min` (likely faster on Colab T4 GPU).
