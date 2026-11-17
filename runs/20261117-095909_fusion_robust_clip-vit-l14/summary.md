# Run 20261117-095909_fusion_robust_clip-vit-l14

- **Model:** linear_probe on `clip-vit-l14` embeddings, C=0.003
- **Data:** 5503 train / 1131 val / 1294 test images (split seed 0, grouped by source photo), preprocessing `norm_v2`
- **Commit:** f770f75 · created 2026-11-17T09:59:09

## Test results (classifier alone, normalized images)

| threshold | AUROC | balanced acc | fakes caught (TPR) | reals passed (TNR) | real-damaged passed |
|---|---|---|---|---|---|
| p ≥ 0.5 | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% |
| p ≥ 0.780 (5% FPR on val) | 0.908 | 77.5% | 59.6% | 95.3% | 96.2% |

## Per generator

| generator | AUROC vs reals | TPR (seen in training) | TPR (held out) |
|---|---|---|---|
| gpt-image-2 | 0.843 | 65.4% | – |
| grok-imagine-image | 0.867 | 73.5% | – |
| nano-banana-2 | 0.899 | 82.1% | – |
| qwen-image-2.0-pro | 0.968 | 95.7% | – |
| qwen-image-edit-max | 0.945 | 89.5% | – |
| wan2.7-image-pro | 0.926 | 86.4% | – |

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
| generator=qwen-image-2.0-pro | 162 | 4.3% | 0.0% | 95.7% | 0.0% | 100.0% | 0.0% |
| generator=qwen-image-edit-max | 162 | 10.5% | 0.0% | 89.5% | 0.0% | 100.0% | 0.0% |
| generator=wan2.7-image-pro | 162 | 13.6% | 0.0% | 86.4% | 0.0% | 100.0% | 0.0% |
| subclass=fake_damaged | 972 | 13.6% | 11.7% | 70.4% | 4.3% | 98.7% | 0.0% |
| subclass=real_damaged | 160 | 2.5% | 15.6% | 0.0% | 81.9% | 56.2% | 18.1% |
| subclass=real_undamaged | 162 | 0.0% | 19.8% | 0.0% | 80.2% | 50.6% | 19.8% |

| subclass | auto-approve | human review | reject |
|---|---|---|---|
| fake_damaged | 1.3% | 16.3% | 82.4% |
| real_damaged | 56.2% | 43.8% | 0.0% |
| real_undamaged | 50.6% | 49.4% | 0.0% |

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

## Fusion fitted on val

Classifier scores from `20261117-095249_probe_clip-vit-l14`. Fitted weights: `exif.consistent_camera_record` -0.51, `intake.extension_mismatch` +3.25, `structure.editor_segments` +0.00, `structure.generator_resolution` +2.48, `structure.lossless_format` +1.53; classifier weight 0.84, prior -1.51. Thresholds tuned on val as if every fake were re-saved as JPEG: approve ≤ 0.06, reject ≥ 0.9. Locked at hand-set values: `exif.absent`, `provenance.c2pa_ai_generated`, `provenance.c2pa_untrusted_signer`, `structure.double_compression`.

| policy | scenario | honest auto-approved | honest to review | honest rejected | fakes rejected | fakes to review | fakes auto-approved |
|---|---|---|---|---|---|---|---|
| hand-set | as submitted | 55.6% | 44.4% | 0.0% | 35.8% | 62.3% | 1.9% |
| hand-set | re-saved as JPEG, resized | 55.9% | 44.1% | 0.0% | 33.3% | 64.1% | 2.6% |
| fitted | as submitted | 53.4% | 46.6% | 0.0% | 82.4% | 16.3% | 1.3% |
| fitted | re-saved as JPEG, resized | 54.3% | 45.7% | 0.0% | 33.3% | 64.4% | 2.3% |

Test split. "Re-saved" drops findings a fraudster removes by saving the image as a JPEG at a different size: `intake.extension_mismatch`, `structure.lossless_format`, `structure.generator_resolution`.
