"""
ML Predictive Maintenance Pipeline Tests
Validates sensor pipeline, anomaly detection, failure classification,
and drift monitoring components.
"""
import pytest
import numpy as np
from datetime import datetime, timedelta

from data.sensor_pipeline import (
    SensorReading,
    SensorPipeline,
    EquipmentStatus,
    generate_sensor_data,
)
from models.anomaly_detector import AnomalyDetector
from models.failure_classifier import FailureClassifier, STATUS_LABELS
from monitoring.drift_detector import DriftDetector, DriftResult


def make_reading(
    vibration=3.0, temperature=60.0, pressure=6.0, rpm=3000.0,
    label=EquipmentStatus.NORMAL, equipment_id="EQ-001",
):
    return SensorReading(
        timestamp=datetime.utcnow(),
        equipment_id=equipment_id,
        vibration_ms2=vibration,
        temperature_c=temperature,
        pressure_bar=pressure,
        rpm=rpm,
        label=label,
    )


def generate_feature_matrix(n=100, anomaly_fraction=0.0, seed=42):
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=[3.0, 60.0, 6.0, 3000.0], scale=[0.5, 5.0, 0.3, 50.0], size=(n, 4))
    if anomaly_fraction > 0:
        n_anom = int(n * anomaly_fraction)
        idx = rng.choice(n, n_anom, replace=False)
        normal[idx] += rng.normal(loc=[12.0, 30.0, 2.5, -500.0], scale=[2.0, 5.0, 0.5, 100.0], size=(n_anom, 4))
    return normal


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Sensor Pipeline Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSensorPipeline:

    def test_valid_reading_ingested(self):
        pipe = SensorPipeline()
        r = make_reading()
        assert pipe.ingest(r) is True

    def test_invalid_reading_rejected(self):
        pipe = SensorPipeline()
        bad = make_reading(vibration=-1.0)  # negative vibration invalid
        assert pipe.ingest(bad) is False

    def test_invalid_reading_increments_counter(self):
        pipe = SensorPipeline()
        pipe.ingest(make_reading(vibration=-5.0))
        assert pipe.invalid_count == 1

    def test_buffer_size_increments_on_valid(self):
        pipe = SensorPipeline(window_size=5)
        for _ in range(3):
            pipe.ingest(make_reading())
        assert pipe.buffer_size == 3

    def test_features_none_when_buffer_below_window(self):
        pipe = SensorPipeline(window_size=10)
        for _ in range(5):
            pipe.ingest(make_reading())
        assert pipe.get_features() is None

    def test_features_returned_when_buffer_at_window(self):
        pipe = SensorPipeline(window_size=10)
        for _ in range(10):
            pipe.ingest(make_reading())
        features = pipe.get_features()
        assert features is not None
        assert len(features) == 20  # 4 sensors × 5 stats

    def test_feature_names_length(self):
        pipe = SensorPipeline()
        assert len(pipe.get_feature_names()) == 20

    def test_batch_ingest_counts_valid(self):
        pipe = SensorPipeline()
        readings = [make_reading() for _ in range(5)]
        readings.append(make_reading(vibration=-1.0))  # 1 invalid
        valid_count = pipe.ingest_batch(readings)
        assert valid_count == 5

    def test_clear_empties_buffer(self):
        pipe = SensorPipeline()
        for _ in range(5):
            pipe.ingest(make_reading())
        pipe.clear()
        assert pipe.buffer_size == 0

    def test_to_dataframe_has_correct_columns(self):
        pipe = SensorPipeline()
        pipe.ingest(make_reading())
        df = pipe.to_dataframe()
        assert "vibration_ms2" in df.columns
        assert "temperature_c" in df.columns

    def test_generate_sensor_data_count(self):
        readings = generate_sensor_data(n_samples=50)
        assert len(readings) == 50

    def test_generate_sensor_data_fault_fraction(self):
        readings = generate_sensor_data(n_samples=200, fault_fraction=0.2)
        fault_count = sum(1 for r in readings if r.label != EquipmentStatus.NORMAL)
        # Should be roughly 20% — allow generous tolerance for RNG variation
        assert 10 <= fault_count <= 60

    def test_sensor_reading_validation_out_of_range_temp(self):
        r = make_reading(temperature=500.0)  # above max 200°C
        assert r.is_valid() is False

    def test_sensor_reading_to_dict(self):
        r = make_reading()
        d = r.to_dict()
        assert "equipment_id" in d
        assert "vibration_ms2" in d


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Anomaly Detector Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAnomalyDetector:

    def setup_method(self):
        self.normal_data = generate_feature_matrix(n=200, anomaly_fraction=0.0, seed=1)
        self.mixed_data = generate_feature_matrix(n=100, anomaly_fraction=0.3, seed=2)

    def test_not_fitted_raises_on_predict(self):
        detector = AnomalyDetector()
        with pytest.raises(RuntimeError, match="fitted"):
            detector.predict(self.normal_data[:5])

    def test_fit_sets_fitted_flag(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        assert detector.is_fitted is True

    def test_predict_returns_array(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        result = detector.predict(self.normal_data[:20])
        assert len(result) == 20

    def test_predict_values_are_1_or_minus_1(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        result = detector.predict(self.normal_data[:20])
        assert set(result).issubset({1, -1})

    def test_anomaly_rate_low_for_normal_data(self):
        detector = AnomalyDetector(contamination=0.05)
        detector.fit(self.normal_data)
        rate = detector.anomaly_rate(self.normal_data)
        assert rate <= 0.15  # Should be close to contamination

    def test_anomaly_rate_higher_for_mixed_data(self):
        detector = AnomalyDetector(contamination=0.1)
        detector.fit(self.normal_data)
        normal_rate = detector.anomaly_rate(self.normal_data[:50])
        mixed_rate = detector.anomaly_rate(self.mixed_data)
        assert mixed_rate >= normal_rate

    def test_is_anomaly_returns_boolean_array(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        result = detector.is_anomaly(self.normal_data[:10])
        assert result.dtype == bool

    def test_score_samples_returns_float_array(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        scores = detector.score_samples(self.normal_data[:10])
        assert scores.dtype in (np.float32, np.float64)

    def test_threshold_set_after_fit(self):
        detector = AnomalyDetector()
        detector.fit(self.normal_data)
        assert detector.threshold is not None


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Failure Classifier Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestFailureClassifier:

    def setup_method(self):
        readings = generate_sensor_data(n_samples=300, fault_fraction=0.25, seed=99)
        pipe = SensorPipeline(window_size=5, equipment_id="EQ-001")
        X_list, y_list = [], []
        for r in readings:
            pipe.ingest(r)
            feats = pipe.get_features()
            if feats is not None:
                X_list.append(feats)
                y_list.append(r.label.value)
        self.X = np.array(X_list)
        self.y = np.array(y_list)
        split = int(len(self.X) * 0.8)
        self.X_train, self.X_test = self.X[:split], self.X[split:]
        self.y_train, self.y_test = self.y[:split], self.y[split:]

    def test_not_fitted_raises_on_predict(self):
        clf = FailureClassifier()
        with pytest.raises(RuntimeError, match="fitted"):
            clf.predict(self.X_test[:5])

    def test_fit_marks_fitted(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        assert clf.is_fitted is True

    def test_predict_length_matches_input(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        result = clf.predict(self.X_test)
        assert len(result) == len(self.X_test)

    def test_predict_classes_are_valid(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        result = clf.predict(self.X_test)
        assert set(result).issubset({0, 1, 2})

    def test_predict_proba_shape(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        proba = clf.predict_proba(self.X_test)
        assert proba.shape[1] == clf.n_classes

    def test_predict_proba_sums_to_one(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        proba = clf.predict_proba(self.X_test[:10])
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(10), atol=1e-6)

    def test_predict_status_returns_strings(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        statuses = clf.predict_status(self.X_test[:5])
        assert all(s in STATUS_LABELS.values() for s in statuses)

    def test_evaluate_returns_metrics(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        metrics = clf.evaluate(self.X_test, self.y_test)
        assert "f1_macro" in metrics
        assert "accuracy" in metrics

    def test_accuracy_above_baseline(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        metrics = clf.evaluate(self.X_test, self.y_test)
        # Should beat random (1/3 ≈ 0.33) comfortably
        assert metrics["accuracy"] > 0.5

    def test_top_features_returns_correct_count(self):
        clf = FailureClassifier()
        clf.fit(self.X_train, self.y_train)
        pipe = SensorPipeline()
        names = pipe.get_feature_names()
        top5 = clf.top_features(names, top_n=5)
        assert len(top5) == 5

    def test_fit_empty_data_raises(self):
        clf = FailureClassifier()
        with pytest.raises(ValueError):
            clf.fit(np.array([]).reshape(0, 4), np.array([]))


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Drift Detector Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestDriftDetector:

    def setup_method(self):
        rng = np.random.default_rng(0)
        self.reference = rng.normal(0, 1, size=(500, 4))
        self.stable_current = rng.normal(0, 1, size=(100, 4))
        self.drifted_current = rng.normal(5, 2, size=(100, 4))  # Strong drift

    def test_detect_without_fit_raises(self):
        dd = DriftDetector()
        with pytest.raises(RuntimeError, match="fit_reference"):
            dd.detect(self.stable_current)

    def test_fit_reference_enables_detect(self):
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        results = dd.detect(self.stable_current)
        assert len(results) == 4

    def test_stable_data_returns_stable_status(self):
        # Use larger stable_current to reduce sampling variance for PSI
        rng = np.random.default_rng(0)
        large_stable = rng.normal(0, 1, size=(500, 4))
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        results = dd.detect(large_stable)
        assert all(r.status == "stable" for r in results)

    def test_drifted_data_returns_non_stable(self):
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        results = dd.detect(self.drifted_current)
        assert any(r.is_drifted for r in results)

    def test_psi_higher_for_drifted(self):
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        stable_results = dd.detect(self.stable_current)
        drifted_results = dd.detect(self.drifted_current)
        avg_stable = np.mean([r.psi_score for r in stable_results])
        avg_drifted = np.mean([r.psi_score for r in drifted_results])
        assert avg_drifted > avg_stable

    def test_summary_has_required_keys(self):
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        summary = dd.summary(self.stable_current)
        assert "total_features" in summary
        assert "overall_status" in summary
        assert "max_psi" in summary

    def test_summary_critical_when_drifted(self):
        dd = DriftDetector()
        dd.fit_reference(self.reference)
        summary = dd.summary(self.drifted_current)
        assert summary["overall_status"] in ("warning", "critical")

    def test_feature_names_in_results(self):
        names = ["vibration", "temperature", "pressure", "rpm"]
        dd = DriftDetector(feature_names=names)
        dd.fit_reference(self.reference)
        results = dd.detect(self.stable_current)
        assert [r.feature_name for r in results] == names
