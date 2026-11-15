# FraudGuard API Deployment Validation

**Validation date:** 12 November 2026
**Status:** Passed

## 1. Objective

Validate champion model loading, API inference, monitoring, and prediction persistence.

## 2. Dependency Compatibility

The API dependencies were aligned with the registered champion model artifact.

| Package | Version |
|---|---|
| MLflow | 3.17.0 |
| LightGBM | 4.7.0 |
| NumPy | 1.26.4 |
| Pandas | 2.1.4 |
| scikit-learn | 1.6.1 |
| SciPy | 1.17.1 |
| skops | 0.16.0 |

The API Dockerfile was updated to install application and model dependencies together.

## 3. Champion Model Loading

- Registered model: FraudGuardFraudDetector
- Alias: champion
- Version: 2
- Run ID: 261e7bf5e20943c785ebe79fffa0a0fd

The champion model loaded successfully inside the API container without an InconsistentVersionWarning.

The API request schema and model feature pipeline were verified: both contain 80 fields, with no missing or extra fields.

## 4. Inference Validation

A real HTTP POST request to /predict returned HTTP 200.

```json
{
  "fraud_probability": 0.6300330697314304,
  "predicted_fraud": 0,
  "threshold": 0.8864977431247076
}
```

The prediction was below the configured threshold. This validates inference functionality, not model accuracy.

## 5. Health and Monitoring

- GET /health returned healthy.
- Model loaded: true.
- MLflow reachable: true.
- Feature count: 80.
- GET /metrics exposed Prometheus metrics.
- HTTP requests, inference duration, and prediction metrics were verified.

## 6. Prediction Persistence

The SQLite database was independently inspected inside the API container.

Database: /app/data/monitoring/predictions.db

The latest prediction was present:

| Field | Value |
|---|---|
| Prediction ID | b8270aab-47e1-4a96-b8e2-245012468ef7 |
| Fraud probability | 0.6300330697314304 |
| Predicted fraud | 0 |
| Threshold | 0.8864977431247076 |
| True label | NULL |

Database statistics at validation time:

| Metric | Value |
|---|---:|
| Total predictions | 21 |
| Predicted fraud | 0 |
| Labeled predictions | 4 |
| Actual fraud cases | 2 |
| True positives | 0 |
| False positives | 0 |
| False negatives | 2 |

The labeled sample is too small to establish production model performance.

## 7. Validation Summary

| Check | Result |
|---|---|
| Dependency compatibility | Passed |
| Docker image rebuild | Passed |
| Champion model loading | Passed |
| Feature schema compatibility | Passed |
| Direct model inference | Passed |
| API health endpoint | Passed |
| HTTP prediction endpoint | Passed |
| Prometheus metrics | Passed |
| SQLite persistence | Passed |

## 8. Conclusion

The FraudGuard API passed the tested integration and operational checks. The champion model loads, accepts compatible requests, returns predictions, exposes monitoring metrics, and persists prediction records.

This validation does not establish model accuracy, load capacity, or long-term production reliability.
