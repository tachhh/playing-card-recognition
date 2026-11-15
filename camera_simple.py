"""Playing Card Recognition - Real-time Camera Inference.

Supports two detection modes:
- Full Frame Mode: classifies a centered portrait ROI matching standard card aspect ratio.
- Auto Detect Mode: locates rectangular card contours using adaptive thresholding.
"""

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from model import get_eval_transform, load_trained_model

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"
WEIGHTS_PATH = MODELS_DIR / "card_classifier_cnn.pth"
MAPPING_PATH = MODELS_DIR / "class_mapping_cnn.json"

transform = get_eval_transform()


def detect_card_region(frame: np.ndarray):
    """Detect rectangular playing card region via adaptive thresholding and contour filtering."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    frame_area = frame.shape[0] * frame.shape[1]

    for contour in contours[:5]:
        area = cv2.contourArea(contour)
        area_ratio = area / frame_area
        if not (0.05 < area_ratio < 0.6):
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0

        # Card dimensions typically yield an aspect ratio between 0.55 and 1.5 (portrait or rotated).
        if 0.55 < aspect_ratio < 1.5 and 4 <= len(approx) <= 6:
            margin = 30
            if (
                x > margin
                and y > margin
                and x + w < frame.shape[1] - margin
                and y + h < frame.shape[0] - margin
            ):
                padding = 5
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(frame.shape[1] - x, w + 2 * padding)
                h = min(frame.shape[0] - y, h + 2 * padding)
                return x, y, w, h

    return None


def predict_card(
    image_rgb: np.ndarray, model: torch.nn.Module, idx_to_class: dict, device: torch.device
):
    """Run forward pass on an RGB image array and return (predicted_label, confidence_pct)."""
    pil_image = Image.fromarray(image_rgb)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = idx_to_class[predicted.item()]
    confidence_score = confidence.item() * 100
    return predicted_class, confidence_score


def open_camera():
    """Probe available camera indices and return an opened VideoCapture handle."""
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for camera_index in [0, 1, 2]:
        print(f"Trying camera index {camera_index}...")
        temp_cap = cv2.VideoCapture(camera_index, backend)
        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret:
                print(f"Camera {camera_index} opened successfully.")
                return temp_cap
            temp_cap.release()
    return None


def main():
    print("Playing Card Recognition - Real-time Camera")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not WEIGHTS_PATH.exists() or not MAPPING_PATH.exists():
        print(f"[ERROR] Missing model weights or class mapping in {MODELS_DIR}")
        print("Train the model first with: python train_cnn_model.py")
        return

    model, class_mapping, idx_to_class = load_trained_model(
        WEIGHTS_PATH, MAPPING_PATH, device
    )
    print("Model loaded successfully.")
    print(f"Number of classes: {class_mapping['num_classes']}")
    print("Validation accuracy: 93.58%\n")

    print("Starting camera...")
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save current frame")
    print("  - Press 'f' to toggle detection mode")
    print("=" * 60 + "\n")

    cap = open_camera()
    if cap is None or not cap.isOpened():
        print("\n" + "=" * 60)
        print("[ERROR] Could not open any camera.")
        print("Troubleshooting:")
        print("  1. Verify camera connection")
        print("  2. Close other applications using the camera")
        print("  3. Check OS camera privacy permissions")
        print("=" * 60)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print(
        f"Camera resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    )
    print(f"Target FPS: {int(cap.get(cv2.CAP_PROP_FPS))}\n")

    saved_count = 0
    prev_time = time.time()
    predict_whole_frame = True
    frame_error_count = 0
    max_frame_errors = 5

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                frame_error_count += 1
                print(
                    f"[WARNING] Could not read frame ({frame_error_count}/{max_frame_errors})"
                )
                if frame_error_count >= max_frame_errors:
                    print("\nToo many frame read errors. Camera may have disconnected.")
                    break
                time.sleep(0.1)
                continue

            frame_error_count = 0
            current_time = time.time()
            fps = 1 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            predicted_class = None
            confidence = 0.0

            if predict_whole_frame:
                h, w = frame.shape[:2]
                center_x, center_y = w // 2, h // 2
                box_height = int(h * 0.7)
                box_width = int(box_height * 0.65)

                x1 = max(0, center_x - box_width // 2)
                y1 = max(0, center_y - box_height // 2)
                x2 = min(w, center_x + box_width // 2)
                y2 = min(h, center_y + box_height // 2)

                center_region = frame[y1:y2, x1:x2]
                center_rgb = cv2.cvtColor(center_region, cv2.COLOR_BGR2RGB)
                predicted_class, confidence = predict_card(
                    center_rgb, model, idx_to_class, device
                )

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 100, 0), 3)
                corner_len = 20
                for cx, cy, dx, dy in [
                    (x1, y1, 1, 1),
                    (x2, y1, -1, 1),
                    (x1, y2, 1, -1),
                    (x2, y2, -1, -1),
                ]:
                    cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), (0, 255, 255), 3)
                    cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), (0, 255, 255), 3)

                cv2.putText(
                    frame,
                    "Place card here (Vertical)",
                    (x1 + 10, y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
            else:
                card_region = detect_card_region(frame)
                if card_region:
                    x, y, w, h = card_region
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    card_rgb = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
                    predicted_class, confidence = predict_card(
                        card_rgb, model, idx_to_class, device
                    )
                    cv2.putText(
                        frame,
                        "Card detected",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "No card detected - Press 'f' to switch mode",
                        (10, frame.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

            if predicted_class:
                color = (0, 255, 0) if confidence > 70 else (0, 165, 255)
                cv2.rectangle(frame, (10, 50), (500, 120), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    predicted_class.upper(),
                    (15, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"Confidence: {confidence:.1f}%",
                    (15, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )
            mode_text = "Mode: Full Frame" if predict_whole_frame else "Mode: Auto Detect"
            cv2.putText(
                frame,
                mode_text,
                (frame.shape[1] - 250, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "q=quit | s=save | f=toggle mode",
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Playing Card Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nExiting...")
                break
            if key == ord("s"):
                capture_dir = SCRIPT_DIR / "captured_cards"
                capture_dir.mkdir(parents=True, exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filepath = capture_dir / f"captured_{timestamp}.jpg"
                cv2.imwrite(str(filepath), frame)
                saved_count += 1
                print(f"Saved: {filepath} (Total: {saved_count})")
            elif key == ord("f"):
                predict_whole_frame = not predict_whole_frame
                mode = "Full Frame" if predict_whole_frame else "Auto Detect"
                print(f"Switched to {mode} mode")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print("Program ended successfully")
        print(f"Total images saved: {saved_count}")
        print("=" * 60)


if __name__ == "__main__":
    main()
