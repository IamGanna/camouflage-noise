# CLAUDE.md — Procedural Camouflage vs. Deep Texture Synthesis

Agent rules (plan first, no git writes, no new dependencies): @AGENTS.MD

## Project
Term project for **2110431 Introduction to Digital Imaging / 2147329 Digital Image Processing and Vision Systems** (Chulalongkorn University). Team of 3.

**Title:** "Can Noise Hide Objects from AI? Procedural Camouflage Generation vs. Deep Texture Synthesis"

**Idea:** generate a camouflage texture from the background of a photo, paint it inside the object's mask, then run a pretrained camouflaged-object detector (SINet-V2). **Lower detection = better camouflage.**

The team is made of 2nd-year students. Explain code simply, comment non-obvious steps, and prefer readable code over clever code.

## Pipeline
1. **Data** – COD10K test set (images + binary GT masks), subset of ~300–500 images.
2. **Preprocess** – resize 352×352 + normalize → mask cleaning (morphological open/close, fill holes) → RGB→Lab → background ring (dilated mask minus mask) → Hann window before FFT.
3. **Generate** (fill the mask with texture built from the background ring):
   - `original` – unmodified image (nature's camouflage, reference)
   - `random` – **baseline**: Gaussian noise with the background's per-channel Lab mean/std
   - `spectral` – **adjustment 1 (classical)**: FFT of background sample, keep amplitude, randomize phase, inverse FFT, per Lab channel, then histogram matching (random-phase noise)
   - `gatys` – **adjustment 2 (deep learning)**: Gatys texture synthesis, pretrained VGG-19, Gram-matrix loss, no training
4. **Paint** – composite texture inside mask × object's normalized original luminance (keeps 3D shading) + slight edge feathering.
5. **Detect** – SINet-V2 with official pretrained weights, inference only.
6. **Evaluate** – IoU, F-measure, MAE, S-measure, E-measure, pixel-level confusion matrix (TP/FP/FN/TN), runtime per image.
7. **Analyse** – pick 3 success + 3 failure cases per method; save comparison grids.

No model is trained in this project. If something seems to require training, stop and ask.

## Repo layout
```
camouflage/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── configs/default.yaml      # paths, image size, n_images, gatys steps, seeds
├── src/
│   ├── data.py               # COD10K loading, subset selection, dataset stats
│   ├── preprocess.py         # resize, mask cleaning, Lab, background ring, windowing
│   ├── generators.py         # random, spectral, gatys  (common signature, see below)
│   ├── paint.py              # compositing + shading + feathering
│   ├── detect.py             # SINet-V2 wrapper
│   ├── metrics.py            # IoU, F, MAE, S-measure, E-measure, confusion matrix
│   └── figures.py            # every figure used in the slides
├── scripts/
│   ├── run_generate.py       # data → preprocess → generate → paint, saves images
│   ├── run_detect.py         # runs SINet-V2 on all generated images
│   └── run_eval.py           # metrics → results/results.csv + figures
├── notebooks/colab_main.ipynb  # thin wrapper calling src/ and scripts/
├── external/SINet-V2/        # cloned official repo (do not edit)
├── data/                     # COD10K (git-ignored)
└── results/                  # generated images, predictions, csv, figures (git-ignored)
```

## Conventions
- Python 3.10+, PyTorch, NumPy, OpenCV, scikit-image, matplotlib, pandas, PyYAML.
- All generators share one signature:
  `generate(image_lab: np.ndarray, mask: np.ndarray, bg_ring: np.ndarray, seed: int) -> np.ndarray`
  returning an H×W×3 Lab texture (float32). Register them in a `GENERATORS` dict.
- Images are float32 in [0, 1] (RGB) internally; masks are uint8 {0, 1}.
- **Fixed seeds everywhere** (`seed = image_index`) so results are reproducible.
- Output naming: `results/<method>/<image_id>.png` and `results/pred/<method>/<image_id>.png`.
- Never modify files in `data/` or `external/`.
- Keep functions small and documented with a one-line docstring explaining *why*, not just *what*.

## Running (Colab, free T4 GPU)
```bash
pip install -r requirements.txt
python scripts/run_generate.py --config configs/default.yaml --n 5   # smoke test first
python scripts/run_detect.py   --config configs/default.yaml
python scripts/run_eval.py     --config configs/default.yaml
```
- **Always test on 5 images before a full run.**
- Gatys is the slow step: 256px, ~300 optimization steps, ~200 images. Save each output as soon as it is made and **skip images that already exist** so a Colab disconnect never loses progress (checkpoint to Google Drive).
- SINet-V2 and the noise generators are fast; run them on the full subset.

## Outputs needed for the slides (rubric)
| Rubric item | Output |
|---|---|
| 1. Dataset | sample images+masks grid, category distribution bar chart, object-size histogram, split table |
| 2. Literature | (written by team) SINet/COD10K, Deep Camouflage Images, Location-Free CGN, CamDiff |
| 3. Preprocessing | before/after for each step on one example image |
| 4. Model/pipeline | pipeline diagram + one image shown at every stage |
| 5. Experiments | `results/results.csv` + metric bar chart + one confusion matrix per method |
| 6. Analysis | 3 success + 3 failure grids: original \| random \| spectral \| gatys, each with SINet overlay |

Figures go to `results/figures/`, 300 dpi PNG, readable fonts, consistent colors per method.

## Things to watch
- FFT edge artifacts → always window the background sample before the FFT.
- Spectral noise must be **real-valued**: use a Hermitian-symmetric random phase (or take the real part of `ifft2` after randomizing phase of `fft2` of a real image).
- Clip Lab values to valid ranges before converting back to RGB.
- Background ring may be tiny for large objects; fall back to the whole non-mask area.
- Compute metrics at the GT mask resolution; threshold SINet output at 0.5 for IoU/F/confusion matrix, use raw map for MAE/S/E.

## References
Use these when writing code comments, the README and the literature-review slide. Cite by short name in code (e.g. `# random-phase noise, Galerne et al. 2011`).

### Literature review (the 4 papers required by the rubric)
1. **SINet / COD10K** — D.-P. Fan, G.-P. Ji, G. Sun, M.-M. Cheng, J. Shen, L. Shao. *Camouflaged Object Detection.* CVPR 2020.
   https://openaccess.thecvf.com/content_CVPR_2020/papers/Fan_Camouflaged_Object_Detection_CVPR_2020_paper.pdf
   → introduces the COD10K dataset and the SINet detector. Our dataset and our "judge".
2. **Deep Camouflage Images** — Q. Zhang, G. Yin, Y. Nie, W.-S. Zheng. AAAI 2020.
   https://ojs.aaai.org/index.php/AAAI/article/view/6981
   → hides an object in an image with deep feature optimization. Slow, per-image optimization.
3. **Location-Free Camouflage Generation Network (LCG-Net)** — Y. Li, W. Zhai, Y. Cao, Z.-J. Zha. arXiv 2022.
   https://arxiv.org/pdf/2203.09845
   → feed-forward network for camouflage generation. Needs training.
4. **CamDiff** — X.-J. Luo, S. Wang, Z. Wu, C. Sakaridis, Y. Cheng, D.-P. Fan, L. Van Gool. *Camouflage Image Augmentation via Diffusion Model.* arXiv 2023.
   https://arxiv.org/pdf/2304.05469
   → diffusion model generates camouflaged objects. Heavy and slow.

**Gap:** all prior camouflage generators rely on heavy deep networks (optimization, training or diffusion). Nobody tests whether simple, fast procedural noise can fool a modern camouflage detector.

### Method references (cite on the pipeline / method slides)
- **SINet-V2** — D.-P. Fan, G.-P. Ji, M.-M. Cheng, L. Shao. *Concealed Object Detection.* IEEE TPAMI 2022.
  https://arxiv.org/pdf/2102.10274 — DOI 10.1109/TPAMI.2021.3085766
  Code, pretrained weights and demo: official project page http://mmcheng.net/cod (follow its link to the SINet-V2 GitHub repo).
  → the pretrained detector we run (`detect.py`).
- **Random-phase noise** — B. Galerne, Y. Gousseau, J.-M. Morel. *Random Phase Textures: Theory and Synthesis.* IEEE Transactions on Image Processing, 2011.
  https://researchportal.ip-paris.fr/en/publications/random-phase-textures-theory-and-synthesis/
  Simple reference implementation + explanation: *Micro-Texture Synthesis by Phase Randomization*, IPOL 2011 —
  https://ipol.im/pub/art/2011/ggm_rpn/revisions/2011-09-23/ggm_rpn.html
  → basis of the `spectral` generator (keep FFT amplitude, randomize phase).
- **Wave Noise** — P. Guehl, R. Allègre, G. Gilet, B. Sauvage, M.-P. Cani, J.-M. Dischler. *Multi-Dimensional Procedural Wave Noise.* ACM TOG / SIGGRAPH 2025.
  https://pascalguehl.github.io/siggraph2025-wave-noise/
  → inspiration: textures as sums of random waves with a controlled spectrum.
- **Gatys texture synthesis** — L. A. Gatys, A. S. Ecker, M. Bethge. *Texture Synthesis Using Convolutional Neural Networks.* NeurIPS 2015.
  https://arxiv.org/abs/1505.07376
  → basis of the `gatys` generator (VGG-19 Gram-matrix loss).

### Optional extra
- **LAKE-RED** — P. Zhao, P. Xu, P. Qin, D.-P. Fan, Z. Zhang, G. Jia, B. Zhou, J. Yang. *Camouflaged Images Generation by Latent Background Knowledge Retrieval-Augmented Diffusion.* CVPR 2024.
  https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_LAKE-RED_Camouflaged_Images_Generation_by_Latent_Background_Knowledge_Retrieval-Augmented_Diffusion_CVPR_2024_paper.html
  → newest diffusion-based camouflage generator; mention as state of the art.

### Dataset
- COD10K on Hugging Face: https://huggingface.co/datasets/nobg/COD10K
- Official project page: https://mmcheng.net/cod/