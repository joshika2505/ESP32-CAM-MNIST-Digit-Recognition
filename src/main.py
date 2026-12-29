"""Live ESP32-CAM handwritten digit recognition application.

Connects to the ESP32-CAM MJPEG stream (default port 81, `/stream`), preprocesses
frames into MNIST-style 28x28 tensors, runs CNN inference on the computer, applies
majority-vote stabilisation (4 of last 5 frames, confidence >= 0.60), and sends
stable predictions to the ESP32-CAM control server (default port 80, `/predict`).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Allow running either `python -m src.main` or `python src/main.py`
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.camera_stream import MJPEGStreamReader
from src.config import AppConfig
from src.esp32_client import ESP32Client
from src.inference import DigitRecognizer, PredictionStabilizer
from src.preprocessing import PreprocessResult, get_roi_bounds, preprocess_digit

MAIN_WINDOW = "ESP32-CAM LIVE DIGIT RECOGNITION"
PROCESSED_WINDOW = "MNIST Preprocessed Image"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for runtime overrides."""
    parser = argparse.ArgumentParser(
        description="ESP32-CAM live handwritten digit recognition using CNN and MNIST."
    )
    parser.add_argument("--ip", type=str, help="ESP32-CAM IP address (overrides ESP32_IP).")
    parser.add_argument("--stream-port", type=int, help="MJPEG stream server port (default: 81).")
    parser.add_argument("--control-port", type=int, help="Control server port (default: 80).")
    parser.add_argument("--model", type=Path, help="Path to trained .keras model file.")
    parser.add_argument(
        "--confidence",
        type=float,
        help="Minimum confidence threshold for stabilisation (default: 0.60).",
    )
    parser.add_argument(
        "--capture-mode",
        action="store_true",
        help="Use legacy /capture polling instead of continuous /stream MJPEG video.",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirroring correction.",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> AppConfig:
    """Merge default/environment configuration with CLI arguments."""
    config = AppConfig()
    if args.ip:
        config = replace(config, esp32_ip=args.ip)
    if args.stream_port:
        config = replace(config, stream_port=args.stream_port)
    if args.control_port:
        config = replace(config, control_port=args.control_port)
    if args.model:
        config = replace(config, model_path=args.model)
    if args.confidence is not None:
        config = replace(config, confidence_threshold=args.confidence)
    if args.no_flip:
        config = replace(config, flip_horizontal=False)
    return config


def draw_overlay(
    frame: np.ndarray,
    result: PreprocessResult,
    predicted_digit: Optional[int],
    confidence: float,
    stable_digit: Optional[int],
    connected: bool,
    fps: float,
) -> np.ndarray:
    """Annotate the live video frame with ROI, prediction, confidence, and status."""
    x1, y1, x2, y2 = result.roi_bounds
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if result.digit_bbox is not None:
        bx1, by1, bx2, by2 = result.digit_bbox
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 200, 0), 1)

    if predicted_digit is not None:
        prediction_text = f"Digit: {predicted_digit} | Conf: {confidence * 100:.1f}%"
    else:
        prediction_text = "Place a digit in the center"

    status_text = "CONNECTED" if connected else "RECONNECTING"
    status_color = (0, 255, 0) if connected else (0, 0, 255)
    stable_text = f"OLED: {stable_digit if stable_digit is not None else '-'} | FPS: {fps:.1f}"

    cv2.putText(frame, prediction_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(frame, stable_text, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1)
    cv2.putText(frame, status_text, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_color, 2)
    return frame


def run(config: AppConfig, capture_mode: bool = False) -> int:
    """Run the main live recognition loop until Q or Ctrl+C is pressed."""
    print("Loading CNN model...")
    recognizer = DigitRecognizer(config.model_path)
    print(f"CNN model loaded: {config.model_path}")
    print(f"  Input shape : {recognizer.input_shape}")
    print(f"  Output shape: {recognizer.output_shape}")
    print(f"  Stream URL  : {config.stream_url if not capture_mode else config.capture_url}")
    print(f"  Predict URL : {config.predict_url}")

    stabilizer = PredictionStabilizer(
        window_size=config.stable_frames,
        required_matches=config.required_matches,
        confidence_threshold=config.confidence_threshold,
    )

    stream = None if capture_mode else MJPEGStreamReader(
        stream_url=config.stream_url,
        connect_timeout=config.stream_connect_timeout,
        read_timeout=config.stream_read_timeout,
        chunk_size=config.stream_chunk_size,
        reconnect_delay=config.reconnect_delay,
        max_reconnect_delay=config.max_reconnect_delay,
    )
    esp32 = ESP32Client(
        predict_url=config.predict_url,
        capture_url=config.capture_url,
        predict_timeout=config.predict_timeout,
        capture_timeout=config.capture_timeout,
    )

    print("\nStarting live digit recognition...")
    print("Hold one handwritten digit inside the green box. Press Q to quit.\n")

    last_frame_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            if capture_mode:
                frame = esp32.capture_frame()
                connected = frame is not None
                if not connected:
                    time.sleep(0.5)
                    continue
            else:
                assert stream is not None
                frame, connected = stream.read_frame()
                if frame is None:
                    placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
                    cv2.putText(
                        placeholder,
                        "Connecting to ESP32-CAM...",
                        (18, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 200, 255),
                        1,
                    )
                    cv2.imshow(MAIN_WINDOW, placeholder)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

            now = time.perf_counter()
            dt = now - last_frame_time
            if dt > 0:
                fps = 0.8 * fps + 0.2 * (1.0 / dt)
            last_frame_time = now

            if config.flip_horizontal:
                frame = cv2.flip(frame, 1)

            result = preprocess_digit(
                frame,
                roi_width_ratio=config.roi_width_ratio,
                roi_height_ratio=config.roi_height_ratio,
                min_contour_area=config.min_contour_area,
            )

            predicted_digit: Optional[int] = None
            confidence = 0.0

            if result.model_input is not None:
                prediction = recognizer.predict(result.model_input)
                predicted_digit = prediction.digit
                confidence = prediction.confidence

                new_stable = stabilizer.update(predicted_digit, confidence)
                if new_stable is not None:
                    print(f"\n[Recognition] Stable digit: {new_stable} ({confidence * 100:.1f}%)")
                    esp32.send_prediction(new_stable)
            else:
                stabilizer.clear()

            display_frame = draw_overlay(
                frame,
                result,
                predicted_digit,
                confidence,
                stabilizer.last_sent_digit,
                connected,
                fps,
            )
            cv2.imshow(MAIN_WINDOW, display_frame)

            if result.processed_image is not None:
                zoomed = cv2.resize(
                    result.processed_image,
                    (280, 280),
                    interpolation=cv2.INTER_NEAREST,
                )
                cv2.imshow(PROCESSED_WINDOW, zoomed)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if capture_mode:
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if stream is not None:
            stream.close()
        esp32.close()
        cv2.destroyAllWindows()
        print("\nDigit recognition stopped.")

    return 0


def main() -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    config = resolve_config(args)
    return run(config, capture_mode=args.capture_mode)


if __name__ == "__main__":
    raise SystemExit(main())
