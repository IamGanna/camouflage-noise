# Results

Fill this in after step 17 (full runs). Source for rubric items 5 and 6 and the "Results" section of the report.
Remember: lower detection = better camouflage. So for our methods, a **lower** IoU / F / S / E and a **higher** MAE mean better hiding.

## Main table

Mean over all images (copy from `results/results.csv`).

| Method | n images | IoU | F-measure | MAE | S-measure | E-measure | Runtime / image (s) |
|---|---|---|---|---|---|---|---|
| original | | | | | | | - |
| random | | | | | | | |
| spectral | | | | | | | |
| gatys | | | | | | | |

Note: Gatys runs on 200 images, the others on all images. Also compare all methods on the same 200 images to be fair.

## Main finding

In 2 to 3 sentences: which method hides objects best? Is the fast method (spectral) close to the slow one (gatys)?

## Confusion matrices

Figures: `results/figures/` (one per method). One sentence on what they show:

## Success cases (camouflage worked)

| Method | Image id | IoU | Why it worked (one sentence) |
|---|---|---|---|
| | | | |

## Failure cases (detector still found the object)

| Method | Image id | IoU | Why it failed (one sentence) |
|---|---|---|---|
| | | | |

## Limitations

- 
