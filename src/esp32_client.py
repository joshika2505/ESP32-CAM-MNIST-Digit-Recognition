"""HTTP client for communicating with the ESP32-CAM control server (port 80)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import requests


class ESP32Client:
    """Sends recognised digits to `/predict` and optionally fetches `/capture` snapshots."""

    def __init__(
        self,
        predict_url: str,
        capture_url: Optional[str] = None,
        predict_timeout: float = 3.0,
        capture_timeout: float = 10.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.predict_url = predict_url
        self.capture_url = capture_url
        self.predict_timeout = predict_timeout
        self.capture_timeout = capture_timeout
        self._session = session or requests.Session()
        self._owns_session = session is None

    def send_prediction(self, digit: int) -> bool:
        """POST a single digit (0-9) to the ESP32-CAM `/predict` endpoint."""
        digit_int = int(digit)
        if not 0 <= digit_int <= 9:
            raise ValueError(f"Digit must be between 0 and 9, got {digit_int}.")

        try:
            response = self._session.post(
                self.predict_url,
                data=str(digit_int),
                timeout=self.predict_timeout,
            )
            if response.status_code == 200:
                print(f"[ESP32] OLED updated with digit: {digit_int}")
                return True
            print(f"[ESP32] Unexpected response {response.status_code}: {response.text}")
            return False
        except (requests.RequestException, ConnectionResetError, OSError) as error:
            print(f"[ESP32] Prediction communication error: {error}")
            return False

    def capture_frame(self) -> Optional[np.ndarray]:
        """Fetch a single JPEG frame from `/capture` (fallback/diagnostic mode)."""
        if not self.capture_url:
            return None
        try:
            response = self._session.get(
                self.capture_url,
                timeout=self.capture_timeout,
            )
            response.raise_for_status()
            image_array = np.frombuffer(response.content, dtype=np.uint8)
            return cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        except (requests.RequestException, ConnectionResetError, OSError) as error:
            print(f"[ESP32] Capture error: {error}")
            return None

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this client."""
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> "ESP32Client":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
