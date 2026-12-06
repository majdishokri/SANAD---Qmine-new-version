# Internal validation — not official MTEB results

The completed Colab log selected step 1350. Independent internal audit used 941 queries total and 2,171 candidate passages. Domain scores below are proxy nDCG@10, not official benchmark scores.

| Domain | Audit queries | V1 | Selected V5 | Delta (percentage points) |
|---|---:|---:|---:|---:|
| Argument | 307 | 0.520479 | 0.545528 | +2.5049 |
| Biomedical | 62 | 1.000000 | 1.000000 | 0 |
| Finance | 46 | 0.962214 | 0.973084 | +1.0870 |
| General | 500 | 0.977332 | 0.975856 | -0.1476 |
| Science | 26 | 0.985805 | 0.985805 | 0 |

Argument median rank improved 3 to 2; recall@10 moved from 0.723127 to 0.752443. The small finance and science audit samples limit inference. No confidence intervals were supplied. The audit gate required a minimum 0.5 percentage point gain in the worst domain and no per-domain loss greater than 1 percentage point. Internal results support the selected checkpoint, not a public benchmark ranking.

## Negative results

At selection, step 1350 had argument proxy nDCG@10 of 0.505482 versus 0.504202 for its original MFR-calibrated version. Later V5.1 cosine-aware fit, checkpoint averaging and their combination scored 0.504877, 0.504883 and 0.503421 respectively on the argument selection set. V5.1 returned retain_v5. These experiments were not selected and no calibration transform is part of the frozen release.

Do not report synthetic solver convergence as retrieval improvement. Do not reuse the observed audit as independent confirmation of subsequent modifications.
