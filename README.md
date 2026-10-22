# Can Noise Hide Objects from AI?
**Procedural Camouflage Generation vs. Deep Texture Synthesis**

Term project for 2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems, Chulalongkorn University.

We fill an object's mask with a camouflage texture built from the surrounding background, then check whether the pretrained camouflaged-object detector **SINet-V2** can still find it. Lower detection = better camouflage.

| Method | Type |
|---|---|
| `original` | unmodified image (reference) |
| `random` | Gaussian noise with background Lab mean/std (baseline) |
| `spectral` | random-phase noise (Galerne et al. 2011) |
| `gatys` | VGG-19 Gram-matrix texture synthesis (Gatys et al. 2015) |

No model is trained.

## Setup
```bash
pip install -r requirements.txt
git clone <SINet-V2 repo, linked from http://mmcheng.net/cod> external/SINet-V2
# put the pretrained weights where configs/default.yaml points
# download COD10K (https://huggingface.co/datasets/nobg/COD10K) into data/COD10K
```

## Run
```bash
python scripts/run_generate.py --config configs/default.yaml --n 5   # smoke test first
python scripts/run_detect.py   --config configs/default.yaml
python scripts/run_eval.py     --config configs/default.yaml
```
Outputs go to `results/` (images, predictions, `results.csv`, `figures/`). On Colab, use `notebooks/colab_main.ipynb`.

## Layout
```
configs/    settings (paths, sizes, seeds)
src/        data, preprocess, generators, paint, detect, metrics, figures
scripts/    run_generate, run_detect, run_eval
notebooks/  Colab wrapper
external/   SINet-V2 (cloned, never edited)
data/       COD10K (git-ignored)
results/    outputs (git-ignored)
```
