"""Centralised configuration for the live digit recognition application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional convenience dependency
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings for streaming, preprocessing, inference, and ESP32 communication."""

    esp32_ip: str = os.getenv("ESP32_IP", "192.168.1.100")
    control_port: int = int(os.getenv("ESP32_CONTROL_PORT", "80"))
    stream_port: int = int(os.getenv("ESP32_STREAM_PORT", "81"))

    model_path: Path = Path(
        os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "digit_cnn.keras"))
    )

    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
    stable_frames: int = int(os.getenv("STABLE_FRAMES", "5"))
    required_matches: int = int(os.getenv("REQUIRED_MATCHES", "4"))

    roi_width_ratio: float = float(os.getenv("ROI_WIDTH_RATIO", "0.70"))
    roi_height_ratio: float = float(os.getenv("ROI_HEIGHT_RATIO", "0.75"))
    min_contour_area: float = float(os.getenv("MIN_CONTOUR_AREA", "30.0"))
    flip_horizontal: bool = _get_bool("FLIP_HORIZONTAL", True)

    stream_connect_timeout: float = float(os.getenv("STREAM_CONNECT_TIMEOUT", "10.0"))
    stream_read_timeout: float = float(os.getenv("STREAM_READ_TIMEOUT", "15.0"))
    stream_chunk_size: int = int(os.getenv("STREAM_CHUNK_SIZE", "4096"))
    reconnect_delay: float = float(os.getenv("RECONNECT_DELAY", "1.5"))
    max_reconnect_delay: float = float(os.getenv("MAX_RECONNECT_DELAY", "10.0"))

    predict_timeout: float = float(os.getenv("PREDICT_TIMEOUT", "3.0"))
    capture_timeout: float = float(os.getenv("CAPTURE_TIMEOUT", "10.0"))

    @property
    def stream_url(self) -> str:
        """MJPEG live stream endpoint URL."""
        return f"http://{self.esp32_ip}:{self.stream_port}/stream"

    @property
    def capture_url(self) -> str:
        """Single-frame capture endpoint URL (fallback/debug)."""
        return f"http://{self.esp32_ip}:{self.control_port}/capture"

    @property
    def predict_url(self) -> str:
        """Prediction POST endpoint URL on the ESP32-CAM control server."""
        return f"http://{self.esp32_ip}:{self.control_port}/predict"
