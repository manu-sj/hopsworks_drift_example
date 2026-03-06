# Feature Drift Detection — Batch Pipeline

Detect when production data distributions shift away from the training baseline using Hopsworks feature logging and custom drift tests (PSI + tail testing).

## Use Case

A batch fraud detection pipeline where:
1. A model is trained on historical transaction data
2. Batch predictions are logged via Hopsworks feature logging
3. Drift detection compares logged prediction data against the training baseline
4. A scheduled Hopsworks Job runs drift detection daily and alerts on significant drift

## Prerequisites

- Python 3.9+
- Access to a Hopsworks instance
- Hopsworks API key

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your Hopsworks credentials
```

## Execution Order

| # | Notebook | Description |
|---|----------|-------------|
| 0 | `0_feature_pipeline.ipynb` | Generate synthetic baseline data, create feature groups, ingest into Hopsworks |
| 1 | `1_training_pipeline.ipynb` | Create feature view, train a GradientBoosting fraud model, save to model registry with reference drift metrics |
| 2 | `2_batch_inference_pipeline.ipynb` | Ingest drifted data, run batch predictions, log features + predictions via `fv.log()` |
| 3 | `3_drift_detection.ipynb` | Detect drift using PSI + tail testing, visualize results, trigger alerts |
| 4 | `4_schedule_drift_detection.ipynb` | Upload drift notebook and schedule it as a recurring Hopsworks Job |

Run notebooks in order — each builds on the previous one.
