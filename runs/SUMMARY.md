# Results across all runs

1 run(s). Each run's details are in `runs/<run_id>/summary.md` and `results.xlsx`, and every metric from every run is in `all_runs.xlsx`.

| run | model | test AUROC | balanced acc | fakes caught | reals passed | real-damaged passed | TPR @5% FPR | unseen-generator TPR | worst robustness AUROC | pipeline balanced acc |
|---|---|---|---|---|---|---|---|---|---|---|
| `20261116-114148_probe_clip-vit-b16` | linear_probe (clip-vit-b16) | 0.886 | 79.9% | 78.1% | 81.7% | 86.9% | 55.0% | 71.7% | 0.852 (jpeg_q70) | 73.7% |

**Best test AUROC:** `20261116-114148_probe_clip-vit-b16` (linear_probe, clip-vit-b16) at 0.886.

Reading guide:
- *Reals passed* and *real-damaged passed* count most: a miss there accuses an honest customer.
- *Unseen-generator TPR* is the mean leave-one-generator-out detection rate, a stand-in for the next new generator.
- *Pipeline balanced acc* scores the whole system on the original files, with metadata and classifier fused in `risk.py`. Fakes count as correct when routed to reject or review, reals when auto-approved.
