# Claim consistency run 20261117-101338_claims_clip-vit-l14

- **Model:** logistic regression on CLIP `clip-vit-l14` similarity features ['s_claim', 's_claim_rel', 's_damage_gap'], coef {'s_claim': -1.4052000045776367, 's_claim_rel': -0.019200000911951065, 's_damage_gap': -0.7010999917984009}
- **Threshold:** p(inconsistent) ≥ 0.733, set to flag ≤ 5% of val honest claims
- **Commit:** 0b550ca

## Test: how often each pair type is flagged

| pair type | should be | n | flagged | AUROC vs honest | zero-shot AUROC (s_claim_rel) |
|---|---|---|---|---|---|
| honest | passed | 130 | 5.4% | – | – |
| consistent_fake | passed (made to match) | 972 | 11.5% | 0.508 | 0.361 |
| no_damage_shown | flagged | 162 | 35.2% | 0.817 | 0.427 |
| wrong_item | flagged | 202 | 69.3% | 0.899 | 0.906 |
