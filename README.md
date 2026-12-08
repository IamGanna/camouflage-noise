# Can Noise Hide Objects from AI?
**Procedural Camouflage Generation vs. Deep Texture Synthesis**

Term project for 2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems, Chulalongkorn University. Team of 3.

## The idea

We take a photo from the COD10K dataset and cover the object with a new texture made from its own background. Then we ask a pretrained camouflage detector, **SINet-V2**, to find the object again.

If the detector cannot find it, the camouflage worked. **Lower detection = better camouflage.**

The question: can simple, fast noise hide an object as well as a slow deep-learning method?

## The four methods

| Method | What it does | Role |
|---|---|---|
| `original` | The unmodified photo (nature's own camouflage) | Reference |
| `random` | Gaussian noise with the same color mean and spread as the background | Baseline |
| `spectral` | Random-phase noise: keep the background's FFT amplitude, randomize the phase (Galerne et al. 2011) | Classical method |
| `gatys` | Texture synthesis with a pretrained VGG-19 network and a Gram-matrix loss (Gatys et al. 2015) | Deep-learning method |

**No model is trained in this project.** SINet-V2 and VGG-19 use their published pretrained weights.

## Pipeline

```
COD10K image + mask
  -> preprocess   resize to 352x352, clean mask, RGB -> Lab, take background ring
  -> generate     build a texture from the background (one of the 4 methods)
  -> paint        put the texture inside the mask, keep the object's shading, soften edges
  -> detect       run SINet-V2 (inference only)
  -> evaluate     IoU, F-measure, MAE, S-measure, E-measure, confusion matrix, runtime
```

Words you will see:
- **Lab**: a color space that keeps brightness (L) apart from color (a, b). We work in Lab because it is easier to match colors there.
- **Background ring**: a thin band of pixels just outside the object. The texture is built from it.
- **FFT**: Fast Fourier Transform. It splits an image into waves. The amplitude tells "how strong" each wave is, and the phase tells "where" it is.

## Setup

1. Install the Python packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download COD10K-v3 and unzip it into `data/`, so you have `data/COD10K-v3/Test/Image/` and `data/COD10K-v3/Test/GT_Object/`. Only the 2026 camouflaged (`-CAM-`) test images are used.
   Source: https://huggingface.co/datasets/nobg/COD10K or https://mmcheng.net/cod/
3. Clone the official SINet-V2 repo (linked from http://mmcheng.net/cod) into `external/SINet-V2/`.
4. Put the pretrained weights at `external/SINet-V2/snapshot/Net_epoch_best.pth`.
   All paths are set in [configs/default.yaml](configs/default.yaml).

Do not edit anything inside `data/` or `external/`.

## Run

Start with a five-image smoke test.

```bash
python scripts/run_generate.py --config configs/default.yaml --n 5
python scripts/run_detect.py   --config configs/default.yaml --n 5
python scripts/run_eval.py     --config configs/default.yaml --n 5
python scripts/run_figures.py  --config configs/default.yaml --n 5
```
Then the full run:
```bash
python scripts/run_generate.py --config configs/default.yaml   # makes the camouflaged images
python scripts/run_detect.py   --config configs/default.yaml   # runs SINet-V2 on them
python scripts/run_eval.py     --config configs/default.yaml   # writes the metrics CSV
python scripts/run_figures.py  --config configs/default.yaml   # writes the slide figures
```

Use a separate `results_dir` for the five-image test if you already have a full run. The metric chart and confusion matrices compare the same images across all selected methods. The comparison table also reports each method's results across all its available images.

After choosing the analysis cases in Step 19, run this from the repository root in Python or Colab. Use the config from the evaluation run and pass one ordered list of three IDs per grid. Each image needs an evaluated prediction for every method.

```python
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path("scripts").resolve()))
from run_figures import render_cases

config = yaml.safe_load(Path("configs/default.yaml").read_text())
image_ids = ["first-image-id", "second-image-id", "third-image-id"]
render_cases(config, image_ids, Path(config["paths"]["results_dir"]) / "figures/case_success.png",
             title="Camouflage success cases")
```

**On Colab** (free T4 GPU), use [notebooks/colab_main.ipynb](notebooks/colab_main.ipynb). Save results to Google Drive. Gatys is slow (about 300 steps per image), so generation skips images that already exist. Rerunning detection refreshes the prediction maps for the selected images.

## Outputs

| Path | Content |
|---|---|
| `results/<method>/<image_id>.png` | Camouflaged images |
| `results/pred/<method>/<image_id>.png` | SINet-V2 prediction maps |
| `results/results.csv` | All metrics, one row per method and image |
| `results/figures/` | All figures for the slides (300 dpi PNG) |

## Project layout

```
docs/       plan, literature notes, experiment log, results
configs/    settings: paths, image size, number of images, Gatys steps
src/        data, preprocess, generators, paint, detect, metrics, figures
scripts/    run_generate, run_detect, run_eval, run_figures
notebooks/  Colab wrapper (calls src/ and scripts/)
external/   SINet-V2 (cloned, git-ignored, never edited)
data/       COD10K (git-ignored)
results/    outputs (git-ignored)
```

## Status

The project skeleton is in place. The functions in `src/` and the three scripts are not written yet.

## For the team and AI helpers

- [docs/plan.md](docs/plan.md): step-by-step project plan and checklist.
- [CLAUDE.md](CLAUDE.md): full project description, pipeline details and conventions.
- [AGENTS.MD](AGENTS.MD): rules for AI agents (plan first, no commits, no new dependencies).

## References

- D.-P. Fan et al. *Camouflaged Object Detection.* CVPR 2020. (SINet, COD10K dataset)
- D.-P. Fan, G.-P. Ji, M.-M. Cheng, L. Shao. *Concealed Object Detection.* IEEE TPAMI 2022. (SINet-V2, our detector)
- B. Galerne, Y. Gousseau, J.-M. Morel. *Random Phase Textures: Theory and Synthesis.* IEEE TIP 2011. (`spectral`)
- L. A. Gatys, A. S. Ecker, M. Bethge. *Texture Synthesis Using Convolutional Neural Networks.* NeurIPS 2015. (`gatys`)
- Q. Zhang et al. *Deep Camouflage Images.* AAAI 2020.
- Y. Li et al. *Location-Free Camouflage Generation Network.* arXiv 2022.
- X.-J. Luo et al. *CamDiff: Camouflage Image Augmentation via Diffusion Model.* arXiv 2023.
