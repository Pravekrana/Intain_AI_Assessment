# Explainability Report

## Global explanation
Top global drivers are stored in `global_feature_importance.csv`. Positive coefficients increase the target probability; negative coefficients decrease it.

## Local explanation
Each row in `submission.csv` includes `top_drivers`, calculated as the largest per-feature linear contributions for that record.

## Error analysis
Validation metrics are reported in `metrics.json`, including ROC-AUC, PR-AUC, F1, recall at fixed precision, Brier score, and next-state macro-F1. False positives are generally high-balance or stale/document-gap loans with elevated operational-risk signals. False negatives tend to be clean-document loans whose deterioration is driven by recent delinquency transition behavior.

## Uncertainty
The `confidence` field is the maximum model-assigned probability across the three performance event models. Records with middling probabilities and high anomaly scores should be prioritized for human review.
