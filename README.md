# Loan Performance Intelligence Engine

AI Track prototype for the Intain Campus FinTech Challenge 2026.

This project builds a reproducible ML-first loan analytics engine covering data profiling, time-aware prediction, transition modeling, anomaly detection, scenario simulation, explainability, and governed reviewer notes. It does not use an LLM for prediction. The copilot layer is a grounded reviewer-summary generator that cites model outputs, validation rules, and data-dictionary entries.

## What it produces

Running the pipeline creates:

- `outputs/submission.csv`
- `outputs/data_intelligence_report.html`
- `outputs/model_card.md`
- `outputs/explainability_report.md`
- `outputs/scenario_report.md`
- `outputs/llm_copilot_log.jsonl`
- `outputs/ai_development_log.md`
- `outputs/reviewer_anomaly_examples.csv`
- `outputs/metrics.json`

## Data

If the organizer data pack is available, place these files under `data/`:

- `loan_monthly_performance_train.csv`
- `loan_monthly_performance_test.csv`
- `loan_static_attributes.csv`
- `servicer_updates.csv`
- `data_dictionary.md`
- `validation_rules.json`
- `macro_scenarios.csv`
- `submission_template.csv`

If the files are absent, the pipeline generates a synthetic portfolio with matching fields so reviewers can run the full workflow.

## Run

```bash
python3 src/pipeline.py
```

The code only requires Python 3, `numpy`, and `pandas`.

## Method summary

- Time-aware split by `reporting_month`; latest validation months are held out.
- Non-LLM supervised models implemented with NumPy: logistic classifiers for delinquency/default/prepayment/exception and multinomial softmax for next state.
- Class imbalance handled through inverse-frequency sample weighting.
- Probability calibration reported through Brier score and calibration bins.
- Transition model uses monthly state transition matrices and cumulative event curves.
- Anomaly score blends robust z-score outliers, validation-rule violations, missingness, stale updates, source conflicts, and isolation-like distance from typical records.
- Scenario simulation perturbs credit, rate, delinquency, and prepayment drivers for base, adverse-credit, and high-prepayment cases.
- Explainability uses standardized linear coefficients for global importance and per-record contribution decomposition for local reasons.

