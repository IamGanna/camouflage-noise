# Literature Review

Notes for rubric item 2 (literature slide) and the "Related work" section of the report.
Keep each paper short: 3 to 5 lines per question. Links are in [CLAUDE.md](../CLAUDE.md).

## 1. SINet / COD10K (Fan et al., CVPR 2020)

- **What it does:**
- **How it works (one sentence):**
- **Needs training? Speed?:**
- **Why it matters for us:** our dataset (COD10K) and the base of our detector (SINet-V2).

## 2. Deep Camouflage Images (Zhang et al., AAAI 2020)

- **What it does:**
- **How it works (one sentence):**
- **Needs training? Speed?:**
- **Weakness:**

## 3. Location-Free Camouflage Generation Network, LCG-Net (Li et al., arXiv 2022)

- **What it does:**
- **How it works (one sentence):**
- **Needs training? Speed?:**
- **Weakness:**

## 4. CamDiff (Luo et al., arXiv 2023)

- **What it does:**
- **How it works (one sentence):**
- **Needs training? Speed?:**
- **Weakness:**

## Optional: LAKE-RED (Zhao et al., CVPR 2024)

- **One line:**

## Comparison table

| Paper | Type | Needs training? | Speed per image | Weakness |
|---|---|---|---|---|
| Deep Camouflage Images | Optimization | | | |
| LCG-Net | Feed-forward network | | | |
| CamDiff | Diffusion model | | | |
| **Ours (spectral)** | Procedural noise | No | | |

## The gap

All earlier camouflage generators use heavy deep networks (optimization, training, or diffusion). Nobody has tested whether simple, fast procedural noise can fool a modern camouflage detector. This project tests that.
