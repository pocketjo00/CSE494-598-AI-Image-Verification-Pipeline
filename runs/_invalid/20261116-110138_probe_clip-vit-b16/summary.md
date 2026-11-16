# Run 20261116-110138_probe_clip-vit-b16

- **Model:** linear_probe on `clip-vit-b16` embeddings, C=0.03
- **Data:** 5503 train / 1131 val / 1294 test images (split seed 0, grouped by source photo), preprocessing `norm_v1`
- **Commit:** 6c79380 · created 2026-11-16T11:01:38

## Shortcut check

A model that only sees file size, dimensions and format scores **AUROC 1.000** on the raw files and **0.786** after normalization (0.5 = chance).

## Test results (classifier alone, normalized images)

| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |
|---|---|---|---|---|---|
| p ≥ 0.5 | 0.877 | 78.5% | 78.7% | 78.3% | 81.9% |
| p ≥ 0.801 (5% FPR on val) | 0.877 | 69.8% | 42.4% | 97.2% | 96.9% |

## Per generator

| generator | AUROC vs reals | TPR (seen in training) | TPR (held out) |
|---|---|---|---|
| gpt-image-2 | 0.841 | 73.5% | 54.3% |
| grok-imagine-image | 0.836 | 67.9% | 62.3% |
| nano-banana-2 | 0.827 | 68.5% | 61.1% |
| qwen-image-2.0-pro | 0.936 | 89.5% | 87.7% |
| qwen-image-edit-max | 0.935 | 90.1% | 87.7% |
| wan2.7-image-pro | 0.888 | 82.7% | 79.0% |

## Robustness (perturbation applied to the raw file before normalization)

| condition | AUROC | balanced acc | TPR | TNR | real-damaged TNR |
|---|---|---|---|---|---|
| clean | 0.877 | 78.5% | 78.7% | 78.3% | 81.9% |
| crop_80 | 0.892 | 80.0% | 73.4% | 86.6% | 88.1% |
| jpeg_q70 | 0.838 | 74.4% | 64.6% | 84.2% | 86.2% |
| jpeg_q85 | 0.876 | 77.7% | 76.9% | 78.6% | 83.1% |
| resize_0.5 | 0.870 | 77.9% | 77.6% | 78.3% | 82.5% |
| screenshot | 0.877 | 78.3% | 78.7% | 78.0% | 81.2% |

## Full pipeline on the original files: what each layer caught

Metadata flag = positive metadata evidence or a forced route. Classifier flag = p ≥ 0.5. "Final correct" means fakes went to reject/human review and reals were auto-approved.

| group | n | metadata only | classifier only | both | neither | final correct | final wrong but a layer flagged it |
|---|---|---|---|---|---|---|---|
| generator=gpt-image-2 | 162 | 26.5% | 0.0% | 73.5% | 0.0% | 100.0% | 0.0% |
| generator=grok-imagine-image | 162 | 0.6% | 64.8% | 3.1% | 31.5% | 95.1% | 0.0% |
| generator=nano-banana-2 | 162 | 31.5% | 0.0% | 68.5% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-2.0-pro | 162 | 10.5% | 0.0% | 89.5% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-edit-max | 162 | 9.9% | 0.0% | 90.1% | 0.0% | 100.0% | 0.0% |
| generator=wan2.7-image-pro | 162 | 17.3% | 0.0% | 82.7% | 0.0% | 98.8% | 1.2% |
| subclass=fake_damaged | 972 | 16.0% | 10.8% | 67.9% | 5.2% | 99.0% | 0.2% |
| subclass=real_damaged | 160 | 6.9% | 14.4% | 3.8% | 75.0% | 45.6% | 22.5% |
| subclass=real_undamaged | 162 | 6.2% | 24.7% | 0.6% | 68.5% | 30.2% | 30.9% |

| subclass | auto-approve | human review | reject |
|---|---|---|---|
| fake_damaged | 1.0% | 40.6% | 58.3% |
| real_damaged | 45.6% | 54.4% | 0.0% |
| real_undamaged | 30.2% | 69.8% | 0.0% |

## Errors on test: 70 reals flagged, 207 fakes missed

Highest-scoring real-damaged photos the classifier flagged (review these by eye):

- `Tools & Home Improvement/Negative/Review_007/Image_007_02.jpg`, p=0.955
- `Handmade Products/Negative/Review_008/Image_008_03.jpg`, p=0.920
- `Handmade Products/Negative/Review_008/Image_008_05.jpg`, p=0.876
- `Delivery, Pickup & Dine-Out/Negative/Review_020/Image_020_01.jpg`, p=0.814
- `Video Games/Negative/Review_008/Image_008_03.jpg`, p=0.811
- `Handmade Products/Negative/Review_008/Image_008_01.jpg`, p=0.786
- `Delivery, Pickup & Dine-Out/Negative/Review_020/Image_020_02.jpg`, p=0.764
- `Amazon Fashion/Negative/Review_006/Image_006_01.jpg`, p=0.754
- `Amazon Fashion/Negative/Review_006/Image_006_02.jpg`, p=0.732
- `Video Games/Negative/Review_008/Image_008_05.jpg`, p=0.712

The full list is in the **Errors** sheet of `results.xlsx`.
