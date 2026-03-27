# ML Predictive Maintenance POC

A machine learning POC demonstrating production-grade predictive maintenance for industrial equipment — aligned with the Haystack AI Engineer role requirements.

## Use Case

Predict equipment failures before they occur using multivariate sensor data (vibration, temperature, pressure, RPM). The model classifies operating conditions as NORMAL, WARNING, or CRITICAL — enabling maintenance teams to intervene before costly failures.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   ML Pipeline                                    │
│                                                                 │
│  IoT Sensors → Ingestion → Feature Engineering → Model Train   │
│                                │                    │           │
│                         Anomaly Detection    Classification     │
│                                │                    │           │
│                         Alert Engine ←────── Model Serving     │
│                                │                                │
│                         Monitoring (Drift Detection)            │
└─────────────────────────────────────────────────────────────────┘
```

## ML Components

| Module | Purpose |
|--------|---------|
| `data/sensor_pipeline.py` | IoT sensor data ingestion, feature engineering, windowed aggregations |
| `models/anomaly_detector.py` | Isolation Forest for unsupervised anomaly detection on sensor streams |
| `models/failure_classifier.py` | Random Forest classifier for NORMAL/WARNING/CRITICAL prediction |
| `monitoring/drift_detector.py` | Population Stability Index (PSI) for feature/prediction drift detection |

## Running Tests

```bash
pip install pytest scikit-learn numpy pandas
pytest tests/ -v
```

**Test Coverage: 45+ tests across 4 test classes**
