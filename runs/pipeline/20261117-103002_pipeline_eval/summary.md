# Pipeline evaluation 20261117-103002_pipeline_eval

- **Cases:** test photo+claim cases from `20261117-101338_claims_clip-vit-l14`, classifier scores from `20261117-095249_probe_clip-vit-l14`
- **Policy:** `configs/risk_final.json` (approve ≤ 0.06, reject ≥ 0.9, metadata ≥ 1.0 to corroborate a reject)
- **Commit:** 6345985

## Headline

| legit_auto_approved | legit_to_review | legit_wrongfully_rejected | fraud_rejected | fraud_to_review | fraud_missed | balanced_accuracy | review_load |
|---|---|---|---|---|---|---|---|
| 52.3% | 47.7% | 0.0% | 70.1% | 26.1% | 3.7% | 74.3% | 28.0% |

## Routing

| case_type | n | auto_approve | human_review | reject |
|---|---|---|---|---|
| honest | 130 | 52.3% | 47.7% | 0.0% |
| ai_fake | 972 | 0.5% | 17.1% | 82.4% |
| no_damage_shown | 162 | 24.1% | 75.9% | 0.0% |
| wrong_item | 202 | 3.0% | 29.7% | 67.3% |

## Step flags

| case_type | n | intake | metadata | classifier | claim | any_step |
|---|---|---|---|---|---|---|
| honest | 130 | 0.0% | 0.0% | 16.9% | 5.4% | 22.3% |
| ai_fake | 972 | 66.7% | 84.0% | 82.1% | 11.5% | 96.7% |
| no_damage_shown | 162 | 0.0% | 0.0% | 19.8% | 35.2% | 46.9% |
| wrong_item | 202 | 55.0% | 69.3% | 74.8% | 69.3% | 96.0% |

## Step signal AUROC

| fraud_type | n | intake+metadata (summed weight) | classifier (p AI) | claim (p inconsistent) | fused risk score |
|---|---|---|---|---|---|
| ai_fake | 972 | 0.920 | 0.912 | 0.508 | 0.982 |
| no_damage_shown | 162 | 0.500 | 0.556 | 0.817 | 0.729 |
| wrong_item | 202 | 0.847 | 0.861 | 0.899 | 0.970 |

## Wrong but flagged

| error | n | intake | metadata | classifier | claim | any_step | no_step |
|---|---|---|---|---|---|---|---|
| fraud missed (auto-approved) | 50 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| honest claim sent to review | 62 | 0.0% | 0.0% | 35.5% | 11.3% | 46.8% | 53.2% |
| honest claim rejected | 0 | – | – | – | – | – | – |

## Unique catches

| step | caught_fraud_flagged_only_by_this_step | share_of_caught_fraud |
|---|---|---|
| intake | 0 | 0.0% |
| metadata | 22 | 1.7% |
| classifier | 135 | 10.5% |
| claim | 78 | 6.1% |

## Ablation

| pipeline | legit_auto_approved | legit_to_review | legit_wrongfully_rejected | fraud_rejected | fraud_to_review | fraud_missed | balanced_accuracy | review_load |
|---|---|---|---|---|---|---|---|---|
| all four steps | 52.3% | 47.7% | 0.0% | 70.1% | 26.1% | 3.7% | 74.3% | 28.0% |
| without intake | 52.3% | 47.7% | 0.0% | 50.0% | 46.3% | 3.7% | 74.3% | 46.4% |
| without metadata | 52.3% | 47.7% | 0.0% | 44.5% | 51.6% | 4.0% | 74.2% | 51.2% |
| without classifier | 0.0% | 100.0% | 0.0% | 28.7% | 71.3% | 0.0% | 50.0% | 73.9% |
| without claim | 60.8% | 39.2% | 0.0% | 70.1% | 21.3% | 8.6% | 76.1% | 22.9% |

## Decided by

| decided_by | honest | ai_fake | no_damage_shown | wrong_item |
|---|---|---|---|---|
| approve_blocked_by_claim | 1 | 0 | 0 | 0 |
| approve_threshold | 68 | 5 | 39 | 6 |
| forced_reject | 0 | 324 | 0 | 59 |
| reject_downgraded | 0 | 11 | 0 | 2 |
| reject_threshold | 0 | 477 | 0 | 77 |
| review_band | 61 | 155 | 123 | 58 |

## Step combinations (top 10 per class)

| cases | steps_flagged | n | share | final_correct | auto_approve | human_review | reject |
|---|---|---|---|---|---|---|---|
| fraud | intake+metadata+classifier | 534 | 40.0% | 100.0% | 0.0% | 0.0% | 100.0% |
| fraud | classifier | 135 | 10.1% | 100.0% | 0.0% | 100.0% | 0.0% |
| fraud | metadata+classifier | 135 | 10.1% | 100.0% | 0.0% | 0.0% | 100.0% |
| fraud | none | 126 | 9.4% | 60.3% | 39.7% | 60.3% | 0.0% |
| fraud | intake+metadata+classifier+claim | 106 | 7.9% | 100.0% | 0.0% | 0.0% | 100.0% |
| fraud | claim | 78 | 5.8% | 100.0% | 0.0% | 100.0% | 0.0% |
| fraud | intake+metadata | 75 | 5.6% | 100.0% | 0.0% | 9.3% | 90.7% |
| fraud | intake+metadata+claim | 44 | 3.3% | 100.0% | 0.0% | 18.2% | 81.8% |
| fraud | classifier+claim | 41 | 3.1% | 100.0% | 0.0% | 100.0% | 0.0% |
| fraud | metadata+classifier+claim | 30 | 2.2% | 100.0% | 0.0% | 6.7% | 93.3% |
| legit | none | 101 | 77.7% | 67.3% | 67.3% | 32.7% | 0.0% |
| legit | classifier | 22 | 16.9% | 0.0% | 0.0% | 100.0% | 0.0% |
| legit | claim | 7 | 5.4% | 0.0% | 0.0% | 100.0% | 0.0% |
