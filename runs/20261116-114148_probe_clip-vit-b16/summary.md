# Run 20261116-114148_probe_clip-vit-b16

- **Model:** linear_probe on `clip-vit-b16` embeddings, C=0.03
- **Data:** 5503 train / 1131 val / 1294 test images (split seed 0, grouped by source photo), preprocessing `norm_v2`
- **Commit:** 6c79380 · created 2026-11-16T11:41:48

## Shortcut check

A model that only sees file size, dimensions and format scores **AUROC 1.000** on the raw files and **0.555** after normalization (0.5 = chance).

## Test results (classifier alone, normalized images)

| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |
|---|---|---|---|---|---|
| p ≥ 0.5 | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% |
| p ≥ 0.752 (5% FPR on val) | 0.886 | 75.5% | 55.0% | 96.0% | 95.6% |

## Per generator

| generator | AUROC vs reals | TPR (seen in training) | TPR (held out) |
|---|---|---|---|
| gpt-image-2 | 0.838 | 65.4% | 50.6% |
| grok-imagine-image | 0.856 | 69.8% | 63.0% |
| nano-banana-2 | 0.846 | 71.6% | 63.0% |
| qwen-image-2.0-pro | 0.941 | 90.1% | 88.9% |
| qwen-image-edit-max | 0.933 | 88.9% | 86.4% |
| wan2.7-image-pro | 0.900 | 82.7% | 78.4% |

## Robustness (perturbation applied to the raw file before normalization)

| condition | AUROC | balanced acc | TPR | TNR | real-damaged TNR |
|---|---|---|---|---|---|
| clean | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% |
| crop_80 | 0.904 | 81.1% | 75.8% | 86.3% | 89.4% |
| jpeg_q70 | 0.852 | 75.0% | 63.9% | 86.0% | 88.8% |
| jpeg_q85 | 0.882 | 79.9% | 76.3% | 83.5% | 86.2% |
| resize_0.5 | 0.882 | 80.2% | 77.9% | 82.6% | 86.2% |
| screenshot | 0.885 | 80.8% | 79.3% | 82.3% | 86.2% |

## Full pipeline on the original files: what each layer caught

Metadata flag = positive metadata evidence or a forced route. Classifier flag = p ≥ 0.5. "Final correct" means fakes went to reject/human review and reals were auto-approved.

| group | n | metadata only | classifier only | both | neither | final correct | final wrong but a layer flagged it |
|---|---|---|---|---|---|---|---|
| generator=gpt-image-2 | 162 | 34.6% | 0.0% | 65.4% | 0.0% | 100.0% | 0.0% |
| generator=grok-imagine-image | 162 | 0.0% | 66.0% | 3.7% | 30.2% | 95.7% | 0.0% |
| generator=nano-banana-2 | 162 | 28.4% | 0.0% | 71.6% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-2.0-pro | 162 | 9.9% | 0.0% | 90.1% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-edit-max | 162 | 11.1% | 0.0% | 88.9% | 0.0% | 99.4% | 0.6% |
| generator=wan2.7-image-pro | 162 | 17.3% | 0.0% | 82.7% | 0.0% | 98.1% | 1.9% |
| subclass=fake_damaged | 972 | 16.9% | 11.0% | 67.1% | 5.0% | 98.9% | 0.4% |
| subclass=real_damaged | 160 | 8.1% | 10.6% | 2.5% | 78.8% | 57.5% | 18.8% |
| subclass=real_undamaged | 162 | 5.6% | 22.2% | 1.2% | 71.0% | 39.5% | 25.3% |

| subclass | auto-approve | human review | reject |
|---|---|---|---|
| fake_damaged | 1.1% | 37.9% | 61.0% |
| real_damaged | 57.5% | 41.2% | 1.2% |
| real_undamaged | 39.5% | 60.5% | 0.0% |

## Errors on test: 59 reals flagged, 213 fakes missed

Highest-scoring real-damaged photos the classifier flagged (review these by eye):

- `Tools & Home Improvement/Negative/Review_007/Image_007_02.jpg`, p=0.911
- `Electronics/Negative/Review_004/Image_004_01.jpg`, p=0.894
- `Delivery, Pickup & Dine-Out/Negative/Review_020/Image_020_02.jpg`, p=0.885
- `Handmade Products/Negative/Review_008/Image_008_03.jpg`, p=0.878
- `Hotels & Accommodations/Negative/Review_021/Image_021_02.jpg`, p=0.872
- `Handmade Products/Negative/Review_008/Image_008_05.jpg`, p=0.834
- `Handmade Products/Negative/Review_008/Image_008_01.jpg`, p=0.798
- `Delivery, Pickup & Dine-Out/Negative/Review_059/Image_059_01.jpg`, p=0.732
- `Delivery, Pickup & Dine-Out/Negative/Review_020/Image_020_01.jpg`, p=0.709
- `Delivery, Pickup & Dine-Out/Negative/Review_058/Image_058_01.jpg`, p=0.681

The full list is in the **Errors** sheet of `results.xlsx`.
