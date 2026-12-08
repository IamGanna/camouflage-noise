# Experiment Log

Record of runs, smoke tests, and design decisions for "Can Noise Hide Objects from AI?".

## Decisions

- **Spectral generator (Step 9):** Share one Hermitian-symmetric random phase across all three Lab channels (`L`, `a`, `b`) per Galerne et al. (2011) so cross-channel colour-luminance correlation is preserved. Non-`bg_ring` pixels are filled with the background channel mean before applying the 2D Hann window and FFT, then histogram-matched back to `bg_ring`.
- **Gatys generator (Step 14):** Use frozen pretrained `torchvision` VGG-19 up to `relu5_1` with `AvgPool2d` in place of `MaxPool2d` (Gatys et al. 2015), masked target Gram matrices computed over `bg_ring`, and `Adam` optimization (`lr=0.04`, `256x256`, `300` steps) with `[0, 1]` RGB clamping and background-mean/std noise initialization. Enable `torch.backends.cudnn.deterministic = True` and `benchmark = False` so fixed seeds produce exact reproducible outputs on CUDA.

- Part A (Steps 5, 6, 10, 11): data layout is the official COD10K-v3 zip: `data/COD10K-v3/Test/Image/*.jpg` + `Test/GT_Object/*.png`. Only `-CAM-` images are used (2026 of the 4000 test images); the 1974 `-NonCAM-` images are not camouflage scenes. SINet-V2 note for `detect.py`: build `Network(imagenet_pretrained=False)`, because `True` loads the backbone from a hard-coded path on the authors' machine; `Net_epoch_best.pth` already contains the backbone. Lab uses skimage ranges (L 0 to 100, a/b about -128 to 127) to match the gatys generator. Mask cleaning uses a 5x5 round kernel (open, close, flood-fill holes) and keeps the original mask if cleaning erases it. The background ring is 20 px wide and falls back to the whole non-object area below 1000 px (about 1% of the image). Painting blurs the shading map with sigma 5 px so it keeps the 3D light and shadow but not the object's own fine pattern. Generation time per image goes to `results/runtime.csv`.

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

### 2026-12-05 - Part A smoke test (5 synthetic COD10K-style images, 640x480)
- Code: `src/data.py`, `src/preprocess.py`, `src/paint.py`, `scripts/run_generate.py`
- Environment: local CPU, NumPy 2.5.1, scikit-image 0.26.0 (gatys left out: no torch on this machine)
- Result: 5 images saved for original, random and spectral. A second run skipped all of them. Asserts passed: mask stays 0/1, speck removed, hole filled, tiny object kept, ring never overlaps the mask, ring fallback works, Lab round trip error < 1e-3, background unchanged after painting.
- Runtime: random about 0.06 to 0.10 s, spectral about 0.13 to 0.16 s per image (includes painting).
- Problem found: spectral output has every Lab channel strongly correlated (about +0.83) while the background is not (-0.56, 0.53, -0.64), giving wrong colours. Cause: the same random phase replaces each channel's phase. Adding the random phase to each channel's own phase (Galerne et al. 2011) restores the background correlations (-0.55, 0.53, -0.64). Fixed on 2026-12-06 in `generate_spectral`: the random phase is now multiplied onto each channel's full spectrum. Recheck on all 5 images: output correlations match the background within 0.08, output stays real (imaginary part about 1e-16 of the real part), and the spectral object is almost invisible in the montage.

### 2026-12-06 - First run on real COD10K (5 images)
- Code: `scripts/run_generate.py` with methods original, random, spectral (gatys left out: no torch on this machine)
- Data: `data/COD10K-v3`, 2026 `-CAM-` test images found, subset of 5 (Cat-1394, Caterpillar-1567, Spider-2630, Bird-3236, Mantis-4281)
- Runtime: random about 0.05 s, spectral about 0.11 s per image (including painting)
- Result: all 15 images saved. Visual check: the object's own pattern (e.g. the caterpillar's orange spots) is gone; spectral blends into the background better than random. skimage prints a harmless warning when a few Lab values fall outside the RGB range; they are clipped.

### 2026-12-06 - First full smoke test on Colab T4 (5 images, all 4 methods)
- Code: `scripts/run_generate.py --n 5` on Colab, T4 GPU
- Runtime per image: random 0.03 to 0.12 s, spectral 0.08 to 0.17 s, gatys 7.2 to 7.6 s (first image 27.6 s, includes the one-time VGG-19 download)
- Estimate for the full run: 200 gatys images x about 7.5 s = about 25 minutes; random and spectral on 300 images take under 2 minutes
- Visual check: all methods fill the object; the caterpillar's orange spots are gone in every method. Gatys leaves some dark blobs (caterpillar). The mantis outline stays visible in every method: the background is out of focus (blurry) but the textures are sharp, so the shape stands out. Possible failure case for the analysis slide.
- Colab notes: switching runtime type needs "Disconnect and delete runtime"; install only `pyyaml scikit-image opencv-python` so Colab's GPU torch is not replaced.

### 2026-12-06 - Subset fix, results must be regenerated
- Problem: the full run gave 305 images per method (205 for gatys). The 5 smoke-test images were not part of the 300-image subset, because `select_subset` picked a different random set for every `n`.
- Fix in `src/data.py`: shuffle all 2026 ids once with seed 0 and take the first `n`, without sorting. A smaller `n` is now always the start of a bigger one (checked with asserts for 5, 200, 300): `--n 5` uses the first 5 real images, gatys uses the first 200, and each image keeps the same position (= seed) in every run.
- The image order changed, so the old results do not match their seeds anymore: `results/` was deleted and generated again.
- Other scripts (detect, eval) should take their image list from `select_subset(list_images(data_dir), n_images)`, not from the folder contents.

### 2026-12-06 - Full generation run on Colab T4 (Steps 15 and 16)
- Command: `python scripts/run_generate.py --config configs/default.yaml` (after the subset fix, on an empty `results/`)
- Output: 300 images for original, random, spectral; gatys on the first 200 of the same subset. Saved in `My Drive/camouflage/results/` with `runtime.csv`.
- Visual notes for the analysis slide:
  - Success: thin objects on busy texture (pipefish on coral, pipefish on rock) almost vanish with spectral and gatys.
  - Failure: octopus in front of open water. The background ring also covers the blue water, so spectral and gatys paint bright cyan patches on the octopus, which makes it stand out more than the original.
  - Random always looks like grey-ish speckle noise and keeps the object outline visible.

### 2026-12-07 — SINet-V2 detector check on Colab T4 (Step 7)

- Code: `src/detect.py`. Used the official SINet-V2 revision `5b9844c94d10a03b815c7c7039c194166a9a8ba3` and its published `Net_epoch_best.pth` checkpoint (SHA-256 `460188b602f2b88951918006255a70df829a55512386d8ae74f84423881ddbbb`).
- Data: the official public COD10K test archive, staged in Colab runtime storage. The first five of its 2,026 paired camouflaged test images matched the seed-0 subset in the generation run.
- Official demo: ran on the toad image with OpenCV saving in a temporary copy of the demo. On the same 352 × 352 grid, the wrapper's scores matched the demo exactly after applying the demo's per-image display scaling for the comparison. The wrapper returns the original sigmoid scores for later evaluation.
- All five predictions were finite 352 × 352 float32 maps in [0, 1]. IoU (mask overlap) at a score cutoff of 0.5 on that grid was 0.9046 for Toad-4968, 0.8612 for Owlfly-4674, 0.7713 for Leopard-2068, 0.7185 for Lizard-2142, and 0.7180 for GhostPipefish-322.
- Three wrapper checks passed in Colab. They covered missing weights, strict checkpoint loading on CPU and CUDA, and score maps from a rectangular RGB input on both devices.

### 2026-12-07 — Metric checks on CPU (Step 8)

- Implemented IoU, F-measure with `beta2=0.3`, confusion counts, MAE, S-measure, and adaptive E-measure in `src/metrics.py`.
- Adaptive E-measure labels pixels at or above `min(2 * mean(scores), 1)` as foreground. It uses the [PySODMetrics convention](https://github.com/lartpang/PySODMetrics/blob/main/py_sod_metrics/sod_metrics.py), which divides by the pixel count minus one. Scores can exceed 1, especially for small masks. For a single pixel, the divisor is 1. MAE, S-measure, and adaptive E-measure use float64 calculations on the original scores without rescaling them per image.
- IoU returns 1 if both masks are all background. F-measure returns 0 when no object pixels match.
- Seven checks passed with NumPy 2.4.2. They covered the perfect and missed-object cases, hand-counted confusion counts and F-measure, raw scores, uniform masks, single pixels, and invalid inputs. S-measure and adaptive E-measure matched PySODMetrics to within `1e-12` on 42 synthetic pairs using float64 scores without normalization and masks with at least two pixels.
- After review, ten checks passed. The added checks cover rejection of nonbinary masks, float64 rounding at the adaptive cutoff, and the two-pixel E-measure maximum of 2. Step 13 supplies the binary prediction by applying its `0.5` cutoff.

### 2026-12-07 — Five-image detection run in Colab (Step 12)

- Ran `scripts/run_generate.py` and `scripts/run_detect.py` with `--n 5` in temporary Colab storage on CPU. Used the official public COD10K test split and the same published `Net_epoch_best.pth` checkpoint as in Step 7. The five selected IDs matched the team run. Gatys used 20 optimization steps in the temporary CPU smoke-test config.
- Verified five predictions per method for original, random, spectral, and Gatys. All 20 files were readable single-channel 352 × 352 `uint16` PNGs with the expected names. The first detection run took 25.10 seconds, including setup and model loading.
- Compared all 20 decoded maps with their score arrays from the same detector calls. The maximum absolute error was `7.63e-6` and every pixel stayed on the same side of the `0.5` cutoff. A separate CPU inference call had a maximum difference of `1.15e-5` from its saved map, so the same-call comparison was used to measure the PNG rounding error.
- Six command-line checks passed using temporary image files and a stand-in detector. They covered seeded selection, the Gatys limit, one model load, missing or unreadable inputs, score round trips, and preservation of a previous map when writing its replacement failed.
- After review, detection reads the Gatys cap only when Gatys is selected, predicts each configured method once, and names the method, image ID, and path when the decoder raises an error. The README and Colab smoke-test commands use the same five-image limit. All nine command-line checks passed, and the revised script regenerated all 20 predictions in Colab with a maximum PNG round-trip error of `7.63e-6`.

### 2026-12-08 — Five-image evaluation run in Colab (Step 13)

- Ran generation, detection, and evaluation with `--n 5` on the official COD10K test split in temporary Colab storage. Used a GPU and the standard 300 Gatys optimization steps. [Colab verification run](https://colab.research.google.com/drive/1J1ge1NU4Jc25q4nTvnnlOtUW-09H5s-s?authuser=1#scrollTo=wNiq4VDzzhTj)
- `results.csv` contained 20 unique rows in the expected order, with five rows per method. All metrics were finite. The four confusion counts added up to the number of pixels in each reference mask. All 15 generated rows matched their `runtime.csv` timings, and the five original rows had blank timings.
- Nine command-line checks passed. They covered resizing before thresholding, the configurable cutoff, raw-score metrics, subset order and the Gatys cap, timing lookup, invalid or missing prediction maps, and preserving a previous CSV if evaluation or replacement failed.
- The reviewer found that an unreadable `runtime.csv` stopped evaluation. The script now reports read or parsing errors, keeps any timings already read, and leaves missing timings blank. All 11 command-line checks passed after the fix, including two new timing-log checks. Evaluation on the same five images again produced 20 unique rows, with matching reference pixel counts and all 15 expected timings. [Colab rerun after review](https://colab.research.google.com/drive/1J1ge1NU4Jc25q4nTvnnlOtUW-09H5s-s?authuser=1#scrollTo=TJbis0--09DQ)

### 2026-12-08 — Full detection and evaluation in Colab (Step 17)

- The documented Drive folder was empty in the available account. Rebuilt the inputs from the official COD10K test images with the default configuration and 300 Gatys steps on a T4 GPU. Generation took 1,695.51 seconds. Detection took 45.79 seconds and evaluation took 52.06 seconds.
- Verified 1,100 prediction maps and 1,100 unique CSV rows in the expected order. Original, Random, and Spectral each had 300 rows, and Gatys had 200. The CSV contained 800 generation timings. Each row's confusion counts matched the reference mask's pixel count.
- The T4 run wrote to temporary storage. Colab saved the verification output in the notebook and disconnected before the CSV and maps could be copied. [Full-run verification](https://colab.research.google.com/drive/1CWTDVtxOyWYxhnhR5pgRLWqgx_KRgJmR?authuser=1#scrollTo=u_wL_dzdVlMR)
- Restaged all 1,100 images and the runtime log from the team's shared results folder. Reran detection locally on CPU in four method batches in 175.04 seconds, then evaluated the whole set in 97.64 seconds. Verified the same 1,100 row keys and prediction files, native mask pixel totals, and all 800 timings against the team's log. The CSV and maps are saved in `results/`. [Team generation outputs](https://drive.google.com/drive/folders/11okLfeHrM-hvTqpaM6tJKLmaqVPM_irs)

### 2026-12-08 — Figure smoke test and review (Step 18)

- Ran generation, detection, evaluation, and figure export on the first five official COD10K images in local temporary storage. Used CPU and 20 Gatys steps for this small check. Verified all 20 metric rows and 15 PNGs at 300 dpi, including two three-image analysis-grid examples.
- The review caught a stale-IoU risk when plotting with a different cutoff from the evaluation. The figure script now checks displayed predictions against the CSV's pixel counts and shares the same configuration checks between the CLI and case renderer. The regression checks passed for cutoff mismatch, invalid cutoff, zero Gatys limit, and the standard four-method grid.
- The full figure run took 12.57 seconds and saved 13 slide PNGs under `results/figures/`. Checked their 300 dpi export and reviewed the layout. Verified the plotted means and confusion counts on the same 200 images for all four methods. Mean IoU was 0.611 for Original, 0.639 for Random, 0.398 for Spectral, and 0.304 for Gatys. Two additional analysis grid checks used six actual full-run images before the final case selection in Step 19.
