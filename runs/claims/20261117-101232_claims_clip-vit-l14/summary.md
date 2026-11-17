# Claim consistency run 20261117-101232_claims_clip-vit-l14

- **Model:** logistic regression on CLIP `clip-vit-l14` similarity features ['s_claim', 's_claim_rel', 's_damage_gap'], coef {'s_claim': -0.9779000282287598, 's_claim_rel': -0.6057000160217285, 's_damage_gap': -0.6310999989509583}
- **Threshold:** p(inconsistent) ≥ 0.749, set to flag ≤ 5% of val honest claims
- **Commit:** 0b550ca

## Test: how often each pair type is flagged

| pair type | should be | n | flagged | AUROC vs honest | zero-shot AUROC (s_claim_rel) |
|---|---|---|---|---|---|
| honest | passed | 130 | 5.4% | – | – |
| consistent_fake | passed (made to match) | 972 | 7.7% | 0.460 | 0.372 |
| no_damage_shown | flagged | 162 | 26.5% | 0.741 | 0.428 |
| wrong_item | flagged | 202 | 72.8% | 0.913 | 0.903 |
