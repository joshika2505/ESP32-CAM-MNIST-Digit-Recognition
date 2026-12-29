"""Unit tests for ESP32Client HTTP communication and AppConfig URLs."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np
import requests

from src.config import AppConfig
from src.esp32_client import ESP32Client


class TestAppConfig(unittest.TestCase):
    def test_urls_use_dual_server_ports(self) -> None:
        cfg = AppConfig(esp32_ip="192.168.1.42", control_port=80, stream_port=81)
        self.assertEqual(cfg.stream_url, "http://192.168.1.42:81/stream")
        self.assertEqual(cfg.capture_url, "http://192.168.1.42:80/capture")
        self.assertEqual(cfg.predict_url, "http://192.168.1.42:80/predict")


class TestESP32Client(unittest.TestCase):
    def test_send_prediction_success(self) -> None:
        mock_session = MagicMock()
        mock_response = MagicMock(status_code=200, text="Prediction displayed on OLED")
        mock_session.post.return_value = mock_response

        client = ESP32Client("http://127.0.0.1:80/predict", session=mock_session)
        self.assertTrue(client.send_prediction(7))
        mock_session.post.assert_called_once_with(
            "http://127.0.0.1:80/predict",
            data="7",
            timeout=3.0,
        )

    def test_send_prediction_failure_status(self) -> None:
        mock_session = MagicMock()
        mock_session.post.return_value = MagicMock(status_code=500, text="error")
        client = ESP32Client("http://127.0.0.1:80/predict", session=mock_session)
        self.assertFalse(client.send_prediction(2))

    def test_send_prediction_connection_error(self) -> None:
        mock_session = MagicMock()
        mock_session.post.side_effect = requests.ConnectionError("Connection reset")
        client = ESP32Client("http://127.0.0.1:80/predict", session=mock_session)
        self.assertFalse(client.send_prediction(9))

    def test_send_prediction_invalid_digit_raises(self) -> None:
        client = ESP32Client("http://127.0.0.1:80/predict", session=MagicMock())
        with self.assertRaises(ValueError):
            client.send_prediction(12)

    def test_capture_frame_decodes_jpeg(self) -> None:
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok

        mock_session = MagicMock()
        mock_resp = MagicMock(content=buf.tobytes())
        mock_resp.raise_for_status.return_value = None
        mock_session.get.return_value = mock_resp

        client = ESP32Client(
            "http://127.0.0.1:80/predict",
            capture_url="http://127.0.0.1:80/capture",
            session=mock_session,
        )
        frame = client.capture_frame()
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape, (20, 20, 3))


if __name__ == "__main__":
    unittest.main()
