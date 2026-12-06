# Literature Review

Notes for rubric item 2 (literature slide) and the "Related work" section of the report.
Keep each paper short: 3 to 5 lines per question. Links are in [CLAUDE.md](../CLAUDE.md).

## 1. SINet / COD10K (Fan et al., CVPR 2020)

- **What it does:** Introduces **COD10K**, a large benchmark of 10,000 natural images (6,000 train, 4,000 test across 78 categories), and **SINet**, a baseline camouflaged object detector.
- **How it works (one sentence):** Mimics predator hunting in two stages: a Search module roughly locates hidden candidates across wide receptive fields, and an Identification module refines the fine object mask.
- **Needs training? Speed?:** Supervised training on COD10K; runs at real-time speed (~45 FPS at 352x352 on GPU). Our project uses its successor **SINet-V2** (TPAMI 2022) strictly as a frozen pretrained judge.
- **Why it matters for us:** Provides our dataset (the 2,026 `-CAM-` test images in COD10K) and the detector family (`SINet-V2`) that evaluates how well each camouflage method hides objects.

## 2. Deep Camouflage Images (Zhang et al., AAAI 2020)

- **What it does:** Hides a foreground object inside a background photo so it blends in at first glance while preserving faint clues for close human inspection.
- **How it works (one sentence):** Iteratively optimizes image pixels using pretrained CNN features with an attention-aware camouflage loss (hiding standout features) and a naturalness loss (smoothing boundaries).
- **Needs training? Speed?:** No dataset training required (uses pretrained VGG features), but runs per-image iterative optimization taking tens of seconds to minutes per image.
- **Weakness:** Slow iterative optimization per image, and struggles when hiding objects across boundaries where multiple background textures meet.

## 3. Location-Free Camouflage Generation Network, LCG-Net (Li et al., arXiv 2022)

- **What it does:** Generates camouflaged composites at arbitrary locations in a single forward pass, including regions where multiple background appearances meet.
- **How it works (one sentence):** Uses a VGG-19 encoder and a Position-aligned Structure Fusion (PSF) module to fuse foreground structure with local background appearance in one pass, trained with immerse and background-patch losses.
- **Needs training? Speed?:** Requires end-to-end training on paired foreground masks (e.g., MS-COCO) and natural backgrounds; once trained, runs in one forward pass (hundreds of times faster than optimization methods, under 1 s per image).
- **Weakness:** Requires training data and a heavy neural encoder-decoder, and performance depends on the learned training domain.

## 4. CamDiff (Luo et al., arXiv 2023)

- **What it does:** Augments camouflaged object detection datasets by synthesizing realistic salient objects into existing camouflaged scenes without breaking the original labels.
- **How it works (one sentence):** Uses a pretrained Latent Diffusion Model (LDM) to insert salient objects into camouflaged scenes while keeping the original GT mask, and uses zero-shot CLIP to filter out failed samples.
- **Needs training? Speed?:** Uses pretrained LDM and CLIP without training from scratch, but requires multi-step diffusion denoising plus CLIP filtering per image (heavy GPU usage and several seconds per sample).
- **Weakness:** Heavy and GPU-intensive diffusion + CLIP pipeline, and focuses on adding salient distractors for data augmentation rather than camouflaging a target object into its background.

## Optional: LAKE-RED (Zhao et al., CVPR 2024)

- **One line:** Retrieval-augmented Latent Diffusion model that automatically retrieves latent background knowledge to synthesize camouflage without a manually supplied background, representing the heavy diffusion state of the art.

## Comparison table

| Paper | Type | Needs training? | Speed per image | Weakness |
|---|---|---|---|---|
| Deep Camouflage Images (AAAI 2020) | Optimization | No (VGG optimization) | Slow (tens of s to min) | Per-image optimization; weak on multi-appearance boundaries |
| LCG-Net (arXiv 2022) | Feed-forward network | Yes (end-to-end) | Fast (< 1 s after training) | Needs paired training data; tied to learned domain |
| CamDiff (arXiv 2023) | Diffusion model | No (pretrained LDM + CLIP) | Slow (multi-step denoising) | Heavy GPU cost; adds salient distractors for augmentation |
| **Ours (spectral)** | Procedural noise | No | Very fast (~0.08 s CPU) | No semantic understanding of object shape or context |

## The gap

All earlier camouflage generators use heavy deep networks (optimization, training, or diffusion). Nobody has tested whether simple, fast procedural noise can fool a modern camouflage detector. This project tests that.
