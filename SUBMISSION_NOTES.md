# Create Submission

## Title
Loan Performance Intelligence Engine: ML-First Loan Data Profiling, Risk Prediction, Anomaly Review, and Scenario Simulation

## Description
This prototype is an end-to-end Loan Performance Intelligence Engine for messy loan-level data. It profiles train/test data quality, engineers audit-friendly features, trains non-LLM models for delinquency, default, prepayment, exception review, and next-state prediction, builds a monthly transition model, detects reviewer-ready anomalies, simulates base/adverse/high-prepayment scenarios, and generates grounded reviewer notes.

The core predictive layer is implemented with reproducible NumPy/Pandas models rather than LLM classification. The LLM-style copilot layer is governed: it summarizes model evidence, validation rules, and data-dictionary context, logs prompts/outputs, labels all text as reviewer recommendation only, and includes a rejected overconfident-decision example.

Key artifacts include `submission.csv`, data intelligence report, model card, explainability report, scenario report, reviewer anomaly examples, prompt log, and AI Development Log.

## Theme
AI Track / FinTech / Loan Performance Intelligence

## Snapshots
Upload:
- `submission_assets/snapshot_dashboard.png`
- `submission_assets/snapshot_metrics.png`

## Video URL
Record a 5-minute walkthrough using the demo flow in `SUBMISSION_NOTES.md`, then paste the video link here.

## Presentation
Upload:
- `submission_assets/Loan_Performance_Intelligence_Engine_pitch_deck.pptx`

## Demo Link
Use your hosted repository or notebook/demo URL after uploading. Locally, the runnable prototype is this project folder.

## Repository URL
Paste your GitHub/Bitbucket repository URL after pushing this folder.

## Source Code
Upload:
- `Intain_AI_Assessment_source.zip`

## Instructions to Run
```bash
unzip Intain_AI_Assessment_source.zip
cd Intain_AI_Assessment
python3 -m pip install -r requirements.txt
python3 src/pipeline.py
```

Outputs are written to `outputs/`. If official organizer CSV files are available, place them in `data/` before running; otherwise the pipeline generates a schema-matched synthetic portfolio for reproducible review.

## Custom Attachment
Optional: upload `outputs/submission.csv` or the full `outputs/` folder as additional evidence.
