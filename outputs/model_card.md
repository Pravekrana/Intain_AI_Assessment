# Model Card

## Objective
Predict loan delinquency, default, prepayment, next-state movement, and exception-review need from monthly loan-level records.

## Data
The pipeline reads organizer CSV files from `data/` when available. In their absence it generates a schema-matched synthetic portfolio for reproducible demonstration.

## Validation
Validation is time-aware: older reporting months train the models and later months validate them. This avoids random row leakage across the same loan timeline.

## Models
Binary outcomes use regularized logistic regression implemented in NumPy with inverse-frequency weighting. Next-state prediction uses a regularized multinomial softmax model. Transition curves use observed monthly state-transition probabilities.

## Metrics
```json
{
  "next_3m_delinquency_flag": {
    "roc_auc": 0.8493191856944395,
    "pr_auc": 0.19094044723443118,
    "f1_at_0_5": 0.11768237766436504,
    "recall_at_50_precision": 0.08208955223880597,
    "brier": 0.14836590902851285,
    "positive_rate": 0.022333333333333334
  },
  "next_12m_default_flag": {
    "roc_auc": 1.0,
    "pr_auc": 0.95,
    "f1_at_0_5": 0.5128205128205129,
    "recall_at_50_precision": 1.0,
    "brier": 0.005779781504116009,
    "positive_rate": 0.0016666666666666668
  },
  "next_12m_prepayment_flag": {
    "roc_auc": 0.9173250451654749,
    "pr_auc": 0.9301549427288562,
    "f1_at_0_5": 0.8181479411216694,
    "recall_at_50_precision": 0.9790987535953979,
    "brier": 0.12202886207925986,
    "positive_rate": 0.4345833333333333
  },
  "exception_required": {
    "roc_auc": 0.9568467547562489,
    "pr_auc": 0.97345249375769,
    "f1_at_0_5": 0.9206929434202161,
    "recall_at_50_precision": 1.0,
    "brier": 0.0791518524234765,
    "positive_rate": 0.528
  },
  "next_state": {
    "macro_f1": 0.44649692386342493
  }
}
```

## Leakage controls
Target labels and future-state fields are excluded from the feature matrix. The split is based on `reporting_month`, not random rows.

## Limitations
The synthetic fallback is for prototype reproducibility and should be replaced with the official judging data. The linear models favor auditability over maximum leaderboard performance. External macro variables are represented through simple scenario shocks rather than full macroeconomic forecasting.

## Known failure modes
Rare default and severe-delinquency events can be under-calibrated in small samples. Servicer-specific operational issues may appear as credit risk if not monitored through post-model review.
