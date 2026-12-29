"""Persistent MJPEG stream reader for the ESP32-CAM `/stream` endpoint."""

from __future__ import annotations

import time
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np
import requests

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
MAX_BUFFER_BYTES = 2 * 1024 * 1024  # 2 MiB guard against corrupt streams


def extract_jpeg_from_buffer(buffer: bytearray) -> Optional[bytes]:
    """Extract the first complete JPEG frame from a mutable byte buffer.

    Removes bytes preceding the SOI marker and consumes the extracted frame
    through its EOI marker. Returns ``None`` if no complete frame is present yet.
    """
    start = buffer.find(JPEG_SOI)
    if start == -1:
        # Keep at most the last byte in case it is the start of 0xFF 0xD8.
        if len(buffer) > 1:
            del buffer[:-1]
        return None

    if start > 0:
        del buffer[:start]

    end = buffer.find(JPEG_EOI, 2)
    if end == -1:
        if len(buffer) > MAX_BUFFER_BYTES:
            buffer.clear()
        return None

    jpeg_end = end + 2
    jpeg_bytes = bytes(buffer[:jpeg_end])
    del buffer[:jpeg_end]
    return jpeg_bytes


def decode_jpeg_frame(jpeg_bytes: bytes) -> Optional[np.ndarray]:
    """Decode raw JPEG bytes into a BGR OpenCV image."""
    if not jpeg_bytes:
        return None
    image_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)


class MJPEGStreamReader:
    """Reads a continuous MJPEG HTTP stream with automatic reconnection."""

    def __init__(
        self,
        stream_url: str,
        connect_timeout: float = 10.0,
        read_timeout: float = 15.0,
        chunk_size: int = 4096,
        reconnect_delay: float = 1.5,
        max_reconnect_delay: float = 10.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.stream_url = stream_url
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.chunk_size = chunk_size
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_delay = max_reconnect_delay

        self._session = session or requests.Session()
        self._owns_session = session is None
        self._response: Optional[requests.Response] = None
        self._byte_iter: Optional[Iterator[bytes]] = None
        self._buffer = bytearray()
        self._current_delay = reconnect_delay
        self.connected = False

    def connect(self) -> bool:
        """Open the persistent HTTP MJPEG stream connection."""
        self.disconnect()
        try:
            response = self._session.get(
                self.stream_url,
                stream=True,
                timeout=(self.connect_timeout, self.read_timeout),
            )
            response.raise_for_status()
            self._response = response
            self._byte_iter = response.iter_content(chunk_size=self.chunk_size)
            self._buffer.clear()
            self._current_delay = self.reconnect_delay
            self.connected = True
            return True
        except requests.RequestException as error:
            print(f"[Stream] Connection error ({self.stream_url}): {error}")
            self.disconnect()
            return False

    def disconnect(self) -> None:
        """Close the active HTTP stream response without tearing down the session."""
        if self._response is not None:
            try:
                self._response.close()
            except Exception:
                pass
        self._response = None
        self._byte_iter = None
        self._buffer.clear()
        self.connected = False

    def close(self) -> None:
        """Close the stream and underlying HTTP session."""
        self.disconnect()
        if self._owns_session:
            self._session.close()

    def read_frame(self) -> Tuple[Optional[np.ndarray], bool]:
        """Read the next decoded BGR frame from the stream.

        Returns ``(frame, is_connected)``. On disconnection the caller can retry
        and this reader will automatically reconnect with exponential backoff.
        """
        if not self.connected or self._byte_iter is None:
            if not self.connect():
                time.sleep(self._current_delay)
                self._current_delay = min(
                    self._current_delay * 1.5,
                    self.max_reconnect_delay,
                )
                return None, False

        try:
            while True:
                jpeg_bytes = extract_jpeg_from_buffer(self._buffer)
                if jpeg_bytes is not None:
                    frame = decode_jpeg_frame(jpeg_bytes)
                    if frame is not None:
                        return frame, True
                    continue

                chunk = next(self._byte_iter, None)
                if chunk is None:
                    print("[Stream] Remote closed MJPEG stream; will reconnect.")
                    self.disconnect()
                    return None, False
                if chunk:
                    self._buffer.extend(chunk)
        except (requests.RequestException, ConnectionResetError, OSError) as error:
            print(f"[Stream] Read error: {error}; will reconnect.")
            self.disconnect()
            return None, False

    def __enter__(self) -> "MJPEGStreamReader":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
