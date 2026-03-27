"""
IoT Sensor Data Pipeline
Handles ingestion, validation, feature engineering, and windowed aggregations
for industrial sensor streams (vibration, temperature, pressure, RPM).
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from datetime import datetime, timedelta
from enum import Enum


class EquipmentStatus(Enum):
    NORMAL = 0
    WARNING = 1
    CRITICAL = 2


@dataclass
class SensorReading:
    timestamp: datetime
    equipment_id: str
    vibration_ms2: float    # m/s² RMS
    temperature_c: float    # Celsius
    pressure_bar: float     # Bar
    rpm: float              # Rotations per minute
    label: Optional[EquipmentStatus] = None

    def is_valid(self) -> bool:
        """Validate sensor reading is within physically possible ranges."""
        return (
            0.0 <= self.vibration_ms2 <= 100.0
            and -40.0 <= self.temperature_c <= 200.0
            and 0.0 <= self.pressure_bar <= 50.0
            and 0.0 <= self.rpm <= 10000.0
        )

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "equipment_id": self.equipment_id,
            "vibration_ms2": self.vibration_ms2,
            "temperature_c": self.temperature_c,
            "pressure_bar": self.pressure_bar,
            "rpm": self.rpm,
            "label": self.label.value if self.label else None,
        }


class SensorPipeline:
    """
    Ingestion and feature engineering pipeline for IoT sensor data.
    Computes rolling statistics (mean, std, max) over configurable windows.
    """

    FEATURE_COLS = ["vibration_ms2", "temperature_c", "pressure_bar", "rpm"]

    def __init__(self, window_size: int = 10, equipment_id: str = "EQ-001"):
        self.window_size = window_size
        self.equipment_id = equipment_id
        self._buffer: List[SensorReading] = []
        self._invalid_count = 0

    def ingest(self, reading: SensorReading) -> bool:
        """Add a reading to the buffer. Returns False if invalid."""
        if not reading.is_valid():
            self._invalid_count += 1
            return False
        self._buffer.append(reading)
        return True

    def ingest_batch(self, readings: List[SensorReading]) -> int:
        """Ingest a batch. Returns number of valid readings accepted."""
        return sum(1 for r in readings if self.ingest(r))

    def get_features(self) -> Optional[np.ndarray]:
        """
        Compute feature vector from current buffer window.
        Returns None if buffer has fewer than window_size readings.
        """
        if len(self._buffer) < self.window_size:
            return None

        window = self._buffer[-self.window_size:]
        df = pd.DataFrame([r.to_dict() for r in window])
        features = []
        for col in self.FEATURE_COLS:
            series = df[col].astype(float)
            features.extend([
                series.mean(),
                series.std(),
                series.max(),
                series.min(),
                series.max() - series.min(),  # range
            ])
        return np.array(features)

    def get_feature_names(self) -> List[str]:
        names = []
        for col in self.FEATURE_COLS:
            for stat in ["mean", "std", "max", "min", "range"]:
                names.append(f"{col}_{stat}")
        return names

    def to_dataframe(self) -> pd.DataFrame:
        """Export buffer to DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self._buffer])

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    @property
    def invalid_count(self) -> int:
        return self._invalid_count

    def clear(self) -> None:
        self._buffer.clear()


def generate_sensor_data(
    n_samples: int = 200,
    equipment_id: str = "EQ-001",
    fault_fraction: float = 0.15,
    seed: int = 42,
) -> List[SensorReading]:
    """
    Generate synthetic sensor data for testing.
    Normal readings are Gaussian; fault readings have higher vibration and temperature.
    """
    rng = np.random.default_rng(seed)
    readings = []
    base_time = datetime(2024, 1, 1, 0, 0, 0)

    for i in range(n_samples):
        ts = base_time + timedelta(seconds=i * 10)
        is_fault = rng.random() < fault_fraction

        if is_fault:
            vibration = float(rng.normal(15.0, 3.0))
            temperature = float(rng.normal(95.0, 8.0))
            pressure = float(rng.normal(8.5, 1.0))
            rpm = float(rng.normal(2800.0, 150.0))
            label = EquipmentStatus.WARNING if vibration < 20 else EquipmentStatus.CRITICAL
        else:
            vibration = float(rng.normal(3.0, 0.5))
            temperature = float(rng.normal(60.0, 5.0))
            pressure = float(rng.normal(6.0, 0.3))
            rpm = float(rng.normal(3000.0, 50.0))
            label = EquipmentStatus.NORMAL

        readings.append(SensorReading(
            timestamp=ts,
            equipment_id=equipment_id,
            vibration_ms2=max(0.0, vibration),
            temperature_c=max(0.0, temperature),
            pressure_bar=max(0.0, pressure),
            rpm=max(0.0, rpm),
            label=label,
        ))
    return readings
