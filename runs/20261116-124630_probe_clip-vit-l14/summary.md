# Run 20261116-124630_probe_clip-vit-l14

- **Model:** linear_probe on `clip-vit-l14` embeddings, C=0.003
- **Data:** 5503 train / 1131 val / 1294 test images (split seed 0, grouped by source photo), preprocessing `norm_v2`
- **Commit:** 34d2010 · created 2026-11-16T12:46:30

## Shortcut check

A model that only sees file size, dimensions and format scores **AUROC 1.000** on the raw files and **0.555** after normalization (0.5 = chance).

## Test results (classifier alone, normalized images)

| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |
|---|---|---|---|---|---|
| p ≥ 0.5 | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% |
| p ≥ 0.780 (5% FPR on val) | 0.908 | 77.5% | 59.6% | 95.3% | 96.2% |

## Per generator

| generator | AUROC vs reals | TPR (seen in training) | TPR (held out) |
|---|---|---|---|
| gpt-image-2 | 0.843 | 65.4% | 51.2% |
| grok-imagine-image | 0.867 | 73.5% | 69.1% |
| nano-banana-2 | 0.899 | 82.1% | 78.4% |
| qwen-image-2.0-pro | 0.968 | 95.7% | 94.4% |
| qwen-image-edit-max | 0.945 | 89.5% | 88.9% |
| wan2.7-image-pro | 0.926 | 86.4% | 85.8% |

## Robustness (perturbation applied to the raw file before normalization)

| condition | AUROC | balanced acc | TPR | TNR | real-damaged TNR |
|---|---|---|---|---|---|
| clean | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% |
| crop_80 | 0.921 | 83.8% | 79.4% | 88.2% | 91.2% |
| jpeg_q70 | 0.881 | 79.3% | 73.3% | 85.4% | 88.8% |
| jpeg_q85 | 0.903 | 81.3% | 81.3% | 81.4% | 81.9% |
| resize_0.5 | 0.904 | 81.8% | 81.7% | 82.0% | 81.9% |
| screenshot | 0.908 | 82.0% | 82.9% | 81.1% | 82.5% |

## Full pipeline on the original files: what each layer caught

Metadata flag = positive metadata evidence or a forced route. Classifier flag = p ≥ 0.5. "Final correct" means fakes went to reject/human review and reals were auto-approved.

| group | n | metadata only | classifier only | both | neither | final correct | final wrong but a layer flagged it |
|---|---|---|---|---|---|---|---|
| generator=gpt-image-2 | 162 | 34.6% | 0.0% | 65.4% | 0.0% | 100.0% | 0.0% |
| generator=grok-imagine-image | 162 | 0.6% | 70.4% | 3.1% | 25.9% | 92.0% | 0.0% |
| generator=nano-banana-2 | 162 | 17.9% | 0.0% | 82.1% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-2.0-pro | 162 | 4.3% | 0.0% | 95.7% | 0.0% | 98.8% | 1.2% |
| generator=qwen-image-edit-max | 162 | 10.5% | 0.0% | 89.5% | 0.0% | 99.4% | 0.6% |
| generator=wan2.7-image-pro | 162 | 13.6% | 0.0% | 86.4% | 0.0% | 98.8% | 1.2% |
| subclass=fake_damaged | 972 | 13.6% | 11.7% | 70.4% | 4.3% | 98.1% | 0.5% |
| subclass=real_damaged | 160 | 8.8% | 13.8% | 1.9% | 75.6% | 57.5% | 20.6% |
| subclass=real_undamaged | 162 | 6.2% | 19.1% | 0.6% | 74.1% | 53.7% | 23.5% |

| subclass | auto-approve | human review | reject |
|---|---|---|---|
| fake_damaged | 1.9% | 30.9% | 67.3% |
| real_damaged | 57.5% | 42.5% | 0.0% |
| real_undamaged | 53.7% | 46.3% | 0.0% |

## Errors on test: 57 reals flagged, 174 fakes missed

Highest-scoring real-damaged photos the classifier flagged (review these by eye):

- `Video Games/Negative/Review_008/Image_008_03.jpg`, p=0.903
- `Tools & Home Improvement/Negative/Review_007/Image_007_02.jpg`, p=0.860
- `Patio, Lawn & Garden/Negative/Review_007/Image_007_07.jpg`, p=0.825
- `Electronics/Negative/Review_007/Image_007_02.jpg`, p=0.814
- `Delivery, Pickup & Dine-Out/Negative/Review_020/Image_020_01.jpg`, p=0.795
- `Video Games/Negative/Review_007/Image_007_04.jpg`, p=0.788
- `Video Games/Negative/Review_008/Image_008_02.jpg`, p=0.777
- `Patio, Lawn & Garden/Negative/Review_007/Image_007_06.jpg`, p=0.766
- `Industrial & Scientific/Negative/Review_011/Image_011_01.jpg`, p=0.746
- `Books/Negative/Review_008/Image_008_02.jpg`, p=0.745

The full list is in the **Errors** sheet of `results.xlsx`.
