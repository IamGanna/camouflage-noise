# Project Plan

Step-by-step plan for "Can Noise Hide Objects from AI?".
Tick a box (`- [x]`) when a step is done. Do not start a step before its "Done when" check from the step before passes.

## How every step works

1. Ask the AI helper to do one step, for example "do step 5".
2. The AI writes a short plan: what it will change, which files, and why (see [AGENTS.MD](../AGENTS.MD)).
3. You read the plan and say OK, or ask for changes.
4. The AI writes the code and runs the "Done when" check.
5. You review the changes and commit them yourself. The AI never commits or pushes.

Rules for every step:
- Test on 5 images before any full run.
- Write every run and every choice in [experiment_log.md](experiment_log.md).
- Never edit `data/` or `external/`.
- No new library without asking first.
- No model training. If a step seems to need training, stop and ask.

## Team split

| Person | Area | Steps |
|---|---|---|
| A | Data, preprocessing, painting, generate script | 5, 6, 10, 11 |
| B | Generators (random, spectral, Gatys) | 9, 14 |
| C | Detector, metrics, detect/eval scripts, figures | 7, 8, 12, 13, 18 |

Write the names here: A = ______, B = ______, C = ______

---

## Phase 0: Setup (everyone)

- [ ] **Step 1. Download the data.**
  Unzip COD10K-v3 into `data/`, so you have `data/COD10K-v3/Test/Image/` and `data/COD10K-v3/Test/GT_Object/`.
  Source: https://huggingface.co/datasets/nobg/COD10K or https://mmcheng.net/cod/

- [ ] **Step 2. Get the detector.**
  Clone the official SINet-V2 repo (linked from http://mmcheng.net/cod) into `external/SINet-V2/`.
  Put the weights at `external/SINet-V2/snapshot/Net_epoch_best.pth`.
  Check the SINet-V2 repo's own requirements. If it needs a package that is not in [requirements.txt](../requirements.txt), ask the team before adding it.

- [ ] **Step 3. Set up Colab.**
  Mount Google Drive, clone this repo there, run `pip install -r requirements.txt`.
  Point `results_dir` in [configs/default.yaml](../configs/default.yaml) to a Drive folder so a disconnect loses nothing.

- [ ] **Step 4. Check the detector works.**
  Done when: SINet-V2's own demo/test script runs on one COD10K image and the output looks like the object.

---

## Phase 1: Building blocks (A, B and C work at the same time)

- [x] **Step 5. Data loading (A)** in [src/data.py](../src/data.py)
  - `list_images`: list all image ids in the test set.
  - `select_subset`: pick `n` ids with a fixed seed, so everyone gets the same subset.
  - `load_pair`: return the image as RGB float32 in [0, 1] and the mask as uint8 {0, 1}.
  - `dataset_stats`: category per image (from the file name) and object size (mask area).

  Done when: loading 5 pairs prints the right shapes and dtypes.

- [x] **Step 6. Preprocessing (A)** in [src/preprocess.py](../src/preprocess.py)
  - `resize`: image and mask to 352x352 (use nearest-neighbour for the mask so it stays 0/1).
  - `clean_mask`: morphological open and close, then fill holes.
  - `rgb_to_lab` / `lab_to_rgb`: clip Lab values to valid ranges before going back to RGB.
  - `background_ring`: dilated mask minus mask. If the ring is too small, use the whole non-mask area.
  - `hann_window`: a 2D window that fades to zero at the edges, used before the FFT.

  Done when: RGB -> Lab -> RGB gives back the same image (tiny error only).

- [x] **Step 7. Detector wrapper (C)** in [src/detect.py](../src/detect.py)
  - `load_model`: import the network from `external/SINet-V2` (do not edit it) and load the weights.
  - `predict`: return a 352x352 probability map in [0, 1].

  Done when: the map for an original COD10K image looks like its ground-truth mask.

- [x] **Step 8. Metrics (C)** in [src/metrics.py](../src/metrics.py)
  - `iou`, `f_measure` (beta^2 = 0.3), `mae`, `s_measure`, `e_measure`, `confusion` (TP, FP, FN, TN).

  Done when: a small test with asserts passes: a perfect prediction gives IoU = 1 and MAE = 0, an all-zero prediction gives IoU = 0.

- [x] **Step 9. Noise generators (B)** in [src/generators.py](../src/generators.py)
  - `generate_random`: Gaussian noise with the background ring's per-channel Lab mean and std.
  - `generate_spectral`: for each Lab channel, take a background sample, apply the Hann window, FFT, keep the amplitude, randomize the phase, inverse FFT, keep the real part, then histogram-match to the background.
  - Register both in the `GENERATORS` dict.

  Done when: the spectral texture looks like the background and has no stripes at the edges.

---

## Phase 2: Connect everything

- [x] **Step 10. Painting (A)** in [src/paint.py](../src/paint.py)
  - `feather`: soften the mask edge by a few pixels.
  - `paint`: put the texture inside the mask, multiply by the object's normalized brightness to keep its 3D shading.

  Done when: a painted image looks natural at the edges and the object still has light and shadow.

- [x] **Step 11. Generate script (A)** in [scripts/run_generate.py](../scripts/run_generate.py)
  For each image (`seed = image_index`) and each method: preprocess, generate, paint, save to `results/<method>/<image_id>.png`. Skip files that already exist.

  Done when: `python scripts/run_generate.py --n 5` makes 5 images for each method.

- [x] **Step 12. Detect script (C)** in [scripts/run_detect.py](../scripts/run_detect.py)
  Load the model once and predict each generated image in the selected subset. Save the scores as 16-bit grayscale PNGs at `results/pred/<method>/<image_id>.png`. Read the full bit depth and divide by `65535` to recover the scores.

- [x] **Step 13. Eval script (C)** in [scripts/run_eval.py](../scripts/run_eval.py)
  Compute metrics at ground-truth resolution. Threshold at 0.5 for IoU, F-measure and the confusion matrix. Use the raw map for MAE, S-measure and E-measure. Write `results/results.csv` (one row per method and image, with runtime).

  Done when: generate -> detect -> eval runs on 5 images with no errors. **This is the key milestone.**

---

## Phase 3: Gatys (B, start as early as possible)

- [x] **Step 14. Gatys generator** in [src/generators.py](../src/generators.py)
  `generate_gatys`: pretrained VGG-19, Gram-matrix loss on the background sample, 256 px, about 300 steps. No training. Register it in `GENERATORS`.

  Done when: it works on 5 images, and you know how many seconds one image takes. Use that number to plan the full run.

---

## Phase 4: Full runs

- [x] **Step 15.** Run `run_generate.py` for `original`, `random`, `spectral` on all ~300 images.
- [x] **Step 16.** Run Gatys on 200 images. If Colab disconnects, run again. Finished images are skipped.
- [x] **Step 17.** Run `run_detect.py` and `run_eval.py` on everything. Check `results/results.csv` has a row for every method and image.

---

## Phase 5: Figures and slides

- [x] **Step 18. Figures (C)** in [src/figures.py](../src/figures.py), saved to `results/figures/` at 300 dpi, same color per method everywhere.

  | Rubric item | Figure |
  |---|---|
  | 1. Dataset | sample images + masks grid, category bar chart, object-size histogram, split table |
  | 3. Preprocessing | before/after for each step on one image |
  | 4. Pipeline | pipeline diagram + one image at every stage |
  | 5. Experiments | metric bar chart + one confusion matrix per method |
  | 6. Analysis | Two grids with 3 success and 3 failure examples across all four methods, each with a SINet overlay. Step 19 supplies the image IDs. |

- [ ] **Step 19. Pick cases.** Use only images with an evaluation row for every method in the grid (200 images with the default config). For each method, rank these images by IoU and use the 3 lowest and 3 highest for success and failure examples. Make the grids.
- [ ] **Step 20. Slides and write-up (everyone).**
  - Literature slide: from [literature.md](literature.md) (can be written any time, start early).
  - Results: fill in [results.md](results.md). Which method hides objects best, and how fast is each one?
  - Update the "Status" section in [README.md](../README.md).

- [ ] **Step 21. Technical report (everyone, only if the teacher asks for one).**
  First ask the teacher: is a report required? Page limit? Template (Markdown, Word, or LaTeX/IEEE)?
  Then write `docs/report.md` (or the LaTeX file) by copying from the other docs:

  | Report section | Comes from |
  |---|---|
  | Abstract | Write last, about 5 sentences |
  | 1. Introduction | The idea and the question ([README.md](../README.md)) |
  | 2. Related work | [literature.md](literature.md) |
  | 3. Method | Pipeline in [CLAUDE.md](../CLAUDE.md) + "Decisions" in [experiment_log.md](experiment_log.md) |
  | 4. Experiments | Dataset figures + setup from [experiment_log.md](experiment_log.md) |
  | 5. Results and analysis | [results.md](results.md) + figures |
  | 6. Conclusion | Did noise beat Gatys? What are the limits? |
  | References | List in [CLAUDE.md](../CLAUDE.md) |
