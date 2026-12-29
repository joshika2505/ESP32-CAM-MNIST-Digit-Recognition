import cv2
import numpy as np
import requests
import tensorflow as tf
import time
import os
from collections import deque, Counter

# ==========================================
# 1. CONFIGURATION
# ==========================================

ESP32_IP = "10.244.105.37"

CAPTURE_URL = f"http://{ESP32_IP}/capture"
PREDICT_URL = f"http://{ESP32_IP}/predict"

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "digit_cnn.keras"
)

CONFIDENCE_THRESHOLD = 0.60
STABLE_FRAMES = 5

# Central region of camera image
ROI_WIDTH_RATIO = 0.70
ROI_HEIGHT_RATIO = 0.75

# ==========================================
# 2. LOAD TRAINED CNN MODEL
# ==========================================

print("Loading CNN model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "digit_cnn.keras not found in this folder!"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("CNN model loaded successfully!")

print("Model input:", model.input_shape)
print("Model output:", model.output_shape)

# ==========================================
# 3. GET IMAGE FROM ESP32-CAM
# ==========================================

def get_camera_frame():

    try:
        response = requests.get(
            CAPTURE_URL,
            timeout=(10,15)
        )

        response.raise_for_status()

        image_array = np.frombuffer(
            response.content,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        return frame

    except requests.RequestException as error:

        print("Camera connection error:", error)

        return None


# ==========================================
# 4. PREPROCESS IMAGE FOR MNIST
# ==========================================

def preprocess_digit(frame):

    height, width = frame.shape[:2]

    # Select the central region of the camera image
    roi_width = int(width * ROI_WIDTH_RATIO)
    roi_height = int(height * ROI_HEIGHT_RATIO)

    x1 = (width - roi_width) // 2
    y1 = (height - roi_height) // 2

    x2 = x1 + roi_width
    y2 = y1 + roi_height

    roi = frame[y1:y2, x1:x2]

    # Convert to grayscale
    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    # Reduce camera noise
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # White paper becomes black background.
    # Black handwriting becomes white foreground.
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find digit contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None, None, None

    # Select the largest contour
    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest_contour) < 30:
        return None, None, None

    # Crop digit
    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    digit_crop = binary[
        y:y+h,
        x:x+w
    ]

    # Resize while preserving aspect ratio
    scale = 20.0 / max(w, h)

    new_width = max(1, int(w * scale))
    new_height = max(1, int(h * scale))

    resized = cv2.resize(
        digit_crop,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Place digit in 28x28 black canvas
    canvas = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas[
        y_offset:y_offset+new_height,
        x_offset:x_offset+new_width
    ] = resized

    # Center the digit using its center of mass
    moments = cv2.moments(canvas)

    if moments["m00"] > 0:

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))

        transform = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y]
        ])

        canvas = cv2.warpAffine(
            canvas,
            transform,
            (28, 28),
            borderValue=0
        )

    # Normalize between 0 and 1
    normalized = canvas.astype(
        "float32"
    ) / 255.0

    # Shape: (1, 28, 28, 1)
    model_input = normalized.reshape(
        1, 28, 28, 1
    )

    return model_input, canvas, (x1, y1, x2, y2)


# ==========================================
# 5. SEND PREDICTION TO OLED
# ==========================================

def send_to_oled(digit):

    try:

        response = requests.post(
            PREDICT_URL,
            data=str(int(digit)),
            timeout=3
        )

        if response.status_code == 200:

            print(
                "OLED updated with digit:",
                digit
            )

        else:

            print(
                "OLED response:",
                response.status_code,
                response.text
            )

    except requests.RequestException as error:

        print("OLED communication error:", error)


# ==========================================
# 6. LIVE RECOGNITION
# ==========================================

prediction_history = deque(
    maxlen=STABLE_FRAMES
)

last_sent_digit = None

print("\nStarting live digit recognition...")
print("Hold one handwritten digit in the CENTER.")
print("Press Q to stop.\n")

while True:

    # Capture latest camera image
    frame = get_camera_frame()

    if frame is None:

        time.sleep(0.5)
        continue
    # Correct mirror image
    frame = cv2.flip(frame, 1)

    # Preprocess image
    model_input, processed_image, roi_coords = (
        preprocess_digit(frame)
    )

    predicted_digit = None
    confidence = 0.0

    if model_input is not None:

        # CNN prediction
        predictions = model.predict(
            model_input,
            verbose=0
        )

        predicted_digit = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            np.max(predictions[0])
        )

        # Keep only sufficiently confident predictions
        if confidence >= CONFIDENCE_THRESHOLD:

            prediction_history.append(
                predicted_digit
            )

        else:

            prediction_history.clear()

        # Majority vote across recent frames
        if len(prediction_history) == STABLE_FRAMES:

            counts = Counter(prediction_history)

            stable_digit, count = counts.most_common(1)[0]

            if count >= 4:

                # Send only when prediction changes
                if stable_digit != last_sent_digit:

                    print(
                        f"\nRecognized digit: {stable_digit}"
                    )

                    send_to_oled(stable_digit)

                    last_sent_digit = stable_digit

    else:

        prediction_history.clear()

    # ======================================
    # 7. DISPLAY LIVE CAMERA AND PREDICTION
    # ======================================

    height, width = frame.shape[:2]

    roi_width = int(width * ROI_WIDTH_RATIO)
    roi_height = int(height * ROI_HEIGHT_RATIO)

    x1 = (width - roi_width) // 2
    y1 = (height - roi_height) // 2

    x2 = x1 + roi_width
    y2 = y1 + roi_height

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    if predicted_digit is not None:

        text = (
            f"Digit: {predicted_digit} "
            f"Confidence: {confidence * 100:.1f}%"
        )

    else:

        text = "Place a digit in the center"

    cv2.putText(
        frame,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "ESP32-CAM LIVE DIGIT RECOGNITION",
        frame
    )

    if processed_image is not None:

        cv2.imshow(
            "MNIST Preprocessed Image",
            cv2.resize(
                processed_image,
                (280, 280),
                interpolation=cv2.INTER_NEAREST
            )
        )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    time.sleep(0.05)


# ==========================================
# 8. CLEANUP
# ==========================================

cv2.destroyAllWindows()

print("\nDigit recognition stopped.")