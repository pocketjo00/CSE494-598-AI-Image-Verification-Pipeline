# Results across all runs

10 run(s). Each run's details are in `runs/<run_id>/summary.md` and `results.xlsx`, and every metric from every run is in `all_runs.xlsx`.

| run | model | test AUROC | balanced acc | fakes caught | reals passed | real-damaged passed | TPR @5% FPR | unseen-generator TPR | worst robustness AUROC | pipeline balanced acc |
|---|---|---|---|---|---|---|---|---|---|---|
| `20261116-114148_probe_clip-vit-b16` | linear_probe (clip-vit-b16) | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% | 55.0% | 71.7% | 0.852 (jpeg_q70) | 73.7% |
| `20261116-124630_probe_clip-vit-l14` | linear_probe (clip-vit-l14) | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% | 59.6% | 78.0% | 0.881 (jpeg_q70) | 76.9% |
| `20261117-093118_external_cospy` | cospy (external) | 0.477 | 47.1% | 35.8% | 58.4% | 53.8% | 1.5% | – | 0.462 (crop_80) | 58.6% |
| `20261117-095239_probe_clip-vit-b16` | linear_probe (clip-vit-b16) | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% | 55.0% | 71.7% | 0.852 (jpeg_q70) | 73.7% |
| `20261117-095249_probe_clip-vit-l14` | linear_probe (clip-vit-l14) | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% | 59.6% | 78.0% | 0.881 (jpeg_q70) | 76.9% |
| `20261117-095256_external_cospy` | cospy (external) | 0.477 | 47.1% | 35.8% | 58.4% | 53.8% | 1.5% | – | 0.462 (crop_80) | 50.0% |
| `20261117-095811_fusion_clip-vit-b16` | linear_probe (clip-vit-b16) | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% | 55.0% | – | 0.852 (jpeg_q70) | 77.7% |
| `20261117-095817_fusion_clip-vit-l14` | linear_probe (clip-vit-l14) | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% | 59.6% | – | 0.881 (jpeg_q70) | 80.9% |
| `20261117-095902_fusion_robust_clip-vit-b16` | linear_probe (clip-vit-b16) | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% | 55.0% | – | 0.852 (jpeg_q70) | 65.8% |
| `20261117-095909_fusion_robust_clip-vit-l14` | linear_probe (clip-vit-l14) | 0.908 | 82.2% | 82.1% | 82.3% | 84.4% | 59.6% | – | 0.881 (jpeg_q70) | 76.0% |

**Best test AUROC:** `20261116-124630_probe_clip-vit-l14` (linear_probe, clip-vit-l14) at 0.908.

Reading guide:
- *Reals passed* and *real-damaged passed* count most: a miss there accuses an honest customer.
- *Unseen-generator TPR* is the mean leave-one-generator-out detection rate, a stand-in for the next new generator.
- *Pipeline balanced acc* scores the whole system on the original files, with metadata and classifier fused in `risk.py`. Fakes count as correct when routed to reject or review, reals when auto-approved.
