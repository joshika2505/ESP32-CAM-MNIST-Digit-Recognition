"""Unit tests for MJPEG stream frame extraction and decoding."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from src.camera_stream import (
    MJPEGStreamReader,
    decode_jpeg_frame,
    extract_jpeg_from_buffer,
)


def make_jpeg_bytes(color=(128, 64, 255)) -> bytes:
    img = np.full((24, 32, 3), color, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok
    return encoded.tobytes()


class TestCameraStream(unittest.TestCase):
    def test_extract_single_and_multiple_frames(self) -> None:
        jpg1 = make_jpeg_bytes((10, 20, 30))
        jpg2 = make_jpeg_bytes((200, 100, 50))
        buf = bytearray(b"garbage\r\n--frame\r\n" + jpg1 + b"\r\n--frame\r\n" + jpg2)

        first = extract_jpeg_from_buffer(buf)
        second = extract_jpeg_from_buffer(buf)
        third = extract_jpeg_from_buffer(buf)

        self.assertEqual(first, jpg1)
        self.assertEqual(second, jpg2)
        self.assertIsNone(third)

    def test_incomplete_frame_waits_for_eoi(self) -> None:
        jpg = make_jpeg_bytes()
        buf = bytearray(jpg[:-10])
        self.assertIsNone(extract_jpeg_from_buffer(buf))
        buf.extend(jpg[-10:])
        self.assertEqual(extract_jpeg_from_buffer(buf), jpg)

    def test_decode_valid_jpeg(self) -> None:
        frame = decode_jpeg_frame(make_jpeg_bytes())
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape, (24, 32, 3))

    def test_mjpeg_reader_with_mocked_session(self) -> None:
        jpg = make_jpeg_bytes()
        payload = b"\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg

        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.iter_content.return_value = iter([payload[:25], payload[25:]])

        mock_session = MagicMock()
        mock_session.get.return_value = mock_response

        reader = MJPEGStreamReader(
            stream_url="http://127.0.0.1:81/stream",
            reconnect_delay=0.01,
            session=mock_session,
        )
        frame, connected = reader.read_frame()
        self.assertTrue(connected)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.shape, (24, 32, 3))
        reader.close()


if __name__ == "__main__":
    unittest.main()
