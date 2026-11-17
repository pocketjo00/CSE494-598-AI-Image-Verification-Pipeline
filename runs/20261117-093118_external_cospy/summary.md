# Run 20261117-093118_external_cospy

- **Model:** cospy (outside detector, scores imported; skipped_nonpositive_slope calibration)
- **Data:** 0 train / 1131 val / 1294 test images (split seed 0, grouped by source photo), preprocessing `norm_v2`
- **Commit:** f9edcbc · created 2026-11-17T09:31:18

## Test results (classifier alone, normalized images)

| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |
|---|---|---|---|---|---|
| p ≥ 0.5 | 0.477 | 47.1% | 35.8% | 58.4% | 53.8% |
| p ≥ 0.989 (5% FPR on val) | 0.477 | 50.0% | 1.5% | 98.4% | 98.1% |

## Per generator

| generator | AUROC vs reals | TPR |
|---|---|---|
| gpt-image-2 | 0.443 | 29.6% |
| grok-imagine-image | 0.451 | 32.1% |
| nano-banana-2 | 0.466 | 35.8% |
| qwen-image-2.0-pro | 0.493 | 38.9% |
| qwen-image-edit-max | 0.526 | 43.2% |
| wan2.7-image-pro | 0.485 | 35.2% |

## Robustness (perturbation applied to the raw file before normalization)

| condition | AUROC | balanced acc | TPR | TNR | real-damaged TNR |
|---|---|---|---|---|---|
| clean | 0.477 | 47.1% | 35.8% | 58.4% | 53.8% |
| crop_80 | 0.462 | 46.4% | 36.9% | 55.9% | 51.2% |
| jpeg_q70 | 0.477 | 47.0% | 36.9% | 57.1% | 56.2% |
| jpeg_q85 | 0.472 | 46.8% | 35.5% | 58.1% | 54.4% |
| resize_0.5 | 0.509 | 48.7% | 46.8% | 50.6% | 47.5% |
| screenshot | 0.487 | 46.9% | 40.3% | 53.4% | 50.0% |

## Full pipeline on the original files: what each layer caught

Metadata flag = positive metadata evidence or a forced route. Classifier flag = p ≥ 0.5. "Final correct" means fakes went to reject/human review and reals were auto-approved.

| group | n | metadata only | classifier only | both | neither | final correct | final wrong but a layer flagged it |
|---|---|---|---|---|---|---|---|
| generator=gpt-image-2 | 162 | 70.4% | 0.0% | 29.6% | 0.0% | 100.0% | 0.0% |
| generator=grok-imagine-image | 162 | 1.9% | 30.2% | 1.9% | 66.0% | 51.2% | 1.2% |
| generator=nano-banana-2 | 162 | 64.2% | 0.0% | 35.8% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-2.0-pro | 162 | 61.1% | 0.0% | 38.9% | 0.0% | 64.8% | 35.2% |
| generator=qwen-image-edit-max | 162 | 56.8% | 0.0% | 43.2% | 0.0% | 71.6% | 28.4% |
| generator=wan2.7-image-pro | 162 | 64.8% | 0.0% | 35.2% | 0.0% | 65.4% | 34.6% |
| subclass=fake_damaged | 972 | 53.2% | 5.0% | 30.8% | 11.0% | 75.5% | 16.6% |
| subclass=real_damaged | 160 | 6.9% | 42.5% | 3.8% | 46.9% | 36.9% | 48.8% |
| subclass=real_undamaged | 162 | 3.7% | 34.0% | 3.1% | 59.3% | 46.3% | 38.3% |

| subclass | auto-approve | human review | reject |
|---|---|---|---|
| fake_damaged | 24.5% | 32.2% | 43.3% |
| real_damaged | 36.9% | 62.5% | 0.6% |
| real_undamaged | 46.3% | 51.9% | 1.9% |

## Errors on test: 134 reals flagged, 624 fakes missed

Highest-scoring real-damaged photos the classifier flagged (review these by eye):

- `Handmade Products/Negative/Review_005/Image_005_02.jpg`, p=1.000
- `Handmade Products/Negative/Review_008/Image_008_04.jpg`, p=0.996
- `Handmade Products/Negative/Review_008/Image_008_01.jpg`, p=0.993
- `Toys & Games/Negative/Review_003/Image_003_01.jpg`, p=0.989
- `Patio, Lawn & Garden/Negative/Review_006/Image_006_05.jpg`, p=0.988
- `Patio, Lawn & Garden/Negative/Review_006/Image_006_02.jpg`, p=0.983
- `Office Products/Negative/Review_006/Image_006_01.jpg`, p=0.980
- `Industrial & Scientific/Negative/Review_011/Image_011_01.jpg`, p=0.977
- `Appliances/Negative/Review_014/Image_014_02.jpg`, p=0.973
- `Patio, Lawn & Garden/Negative/Review_006/Image_006_06.jpg`, p=0.969

The full list is in the **Errors** sheet of `results.xlsx`.
