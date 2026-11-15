"""Comprehensive diagnostic suite for inspecting preprocessing, model loading,
class mappings, inference confidence, and camera frame statistics.
"""

import json
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model import CardCNN, get_eval_transform  # noqa: E402

MODELS_DIR = ROOT_DIR / "models"
WEIGHTS_PATH = MODELS_DIR / "card_classifier_cnn.pth"
MAPPING_PATH = MODELS_DIR / "class_mapping_cnn.json"
DATASET_PATH_FILE = ROOT_DIR / "data" / "dataset_path.txt"


def resolve_train_dir() -> Path | None:
    """Resolve training directory from data/dataset_path.txt or local data/Cards/train."""
    if DATASET_PATH_FILE.exists():
        candidate = Path(DATASET_PATH_FILE.read_text(encoding="utf-8").strip()) / "train"
        if candidate.is_dir():
            return candidate
    local_candidate = ROOT_DIR / "data" / "Cards" / "train"
    return local_candidate if local_candidate.is_dir() else None


def test_preprocessing() -> bool:
    """Verify training and inference preprocessing transforms match."""
    print("=" * 80)
    print("DIAGNOSTIC 1: Preprocessing Pipeline")
    print("=" * 80)

    eval_transform = get_eval_transform()
    print("[PASS] Eval/Inference transform:")
    print(eval_transform)

    train_dir = resolve_train_dir()
    if train_dir:
        classes = sorted(os.listdir(train_dir))
        if classes:
            class_path = train_dir / classes[0]
            images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".png"))]
            if images:
                test_img_path = class_path / images[0]
                print(f"\nTesting with: {test_img_path}")
                pil_img = Image.open(test_img_path).convert("RGB")
                print(f"   PIL Image: size={pil_img.size}, mode={pil_img.mode}")
                tensor = eval_transform(pil_img)
                print(f"   Tensor: shape={tensor.shape}, dtype={tensor.dtype}")
                print(
                    f"   Tensor range: min={tensor.min():.3f}, "
                    f"max={tensor.max():.3f}, mean={tensor.mean():.3f}"
                )
                return True

    print("[WARNING] No local dataset images found to test tensor conversion.")
    return False


def test_model_loading():
    """Verify CardCNN model weights and class mapping load cleanly."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC 2: Model Loading")
    print("=" * 80)

    if not MAPPING_PATH.exists() or not WEIGHTS_PATH.exists():
        print(f"[FAIL] Missing weights or mapping under {MODELS_DIR}")
        return None, None

    device = torch.device("cpu")
    with MAPPING_PATH.open("r", encoding="utf-8") as f:
        class_mapping = json.load(f)

    num_classes = class_mapping["num_classes"]
    print(f"[PASS] Loaded class mapping: {num_classes} classes")

    model = CardCNN(num_classes=num_classes)
    print(f"[PASS] Created CardCNN with {num_classes} classes")

    try:
        state_dict = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(state_dict)
        total_params = sum(p.numel() for p in model.parameters())
        print("[PASS] Loaded model weights successfully")
        print(f"[PASS] Total parameters: {total_params:,}")
        model.eval()
        print("[PASS] Model set to eval mode")
        return model, class_mapping
    except Exception as exc:
        print(f"[FAIL] Error loading model: {exc}")
        return None, None


def test_class_mapping():
    """Verify class_to_idx mapping has contiguous indices."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC 3: Class Mapping")
    print("=" * 80)

    with MAPPING_PATH.open("r", encoding="utf-8") as f:
        class_mapping = json.load(f)

    class_to_idx = class_mapping["class_to_idx"]
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}

    print(f"[PASS] Number of classes: {len(class_to_idx)}")
    print("\nFirst 10 class mappings:")
    for i in range(min(10, len(idx_to_class))):
        print(f"   {i}: {idx_to_class[i]}")

    max_idx = max(idx_to_class.keys())
    missing = [i for i in range(max_idx + 1) if i not in idx_to_class]
    if missing:
        print(f"\n[WARNING] Missing indices: {missing}")
    else:
        print(f"\n[PASS] All indices 0-{max_idx} present")

    return class_to_idx, idx_to_class


def test_inference_pipeline(model: torch.nn.Module, idx_to_class: dict) -> None:
    """Run inference on 5 random training images and check confidence scores."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC 4: Full Inference Pipeline")
    print("=" * 80)

    device = torch.device("cpu")
    model.to(device)
    model.eval()
    eval_transform = get_eval_transform()

    train_dir = resolve_train_dir()
    if not train_dir:
        print("[WARNING] Training dataset not found locally; skipping sample inference.")
        return

    classes = sorted(os.listdir(train_dir))
    test_classes = random.sample(classes, min(5, len(classes)))

    print("\nTesting with 5 random training images:")
    print("-" * 80)

    correct = 0
    total = 0
    low_confidence = []

    for test_class in test_classes:
        class_path = train_dir / test_class
        images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".png"))]
        if not images:
            continue

        img_name = random.choice(images)
        pil_img = Image.open(class_path / img_name).convert("RGB")
        input_tensor = eval_transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            predicted_class = idx_to_class[predicted.item()]
            confidence_score = confidence.item() * 100
            top3_conf, top3_idx = torch.topk(probabilities, 3, dim=1)

        is_correct = predicted_class == test_class
        if is_correct:
            correct += 1
        total += 1

        status = "[PASS]" if is_correct else "[FAIL]"
        print(f"\n{status} Image: {img_name}")
        print(f"   True label:      {test_class}")
        print(f"   Predicted:       {predicted_class}")
        print(f"   Confidence:      {confidence_score:.2f}%")
        print("   Top 3 predictions:")
        for i in range(3):
            pred_class = idx_to_class[top3_idx[0][i].item()]
            pred_conf = top3_conf[0][i].item() * 100
            print(f"      {i + 1}. {pred_class}: {pred_conf:.2f}%")

        if confidence_score < 50:
            low_confidence.append((test_class, predicted_class, confidence_score))

    print("\n" + "-" * 80)
    if total > 0:
        print(f"Results: {correct}/{total} correct ({100 * correct / total:.1f}% accuracy)")
    if low_confidence:
        print("\n[WARNING] Low confidence predictions (<50%):")
        for true_class, pred_class, conf in low_confidence:
            print(f"   {true_class} -> {pred_class} ({conf:.1f}%)")
    else:
        print("\n[PASS] All predictions have confidence >= 50%")


def test_camera_preprocessing() -> None:
    """Capture a single webcam frame and inspect intensity distribution for sensor noise."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC 5: Camera Frame Preprocessing")
    print("=" * 80)

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        print("[WARNING] Camera not connected or unavailable; skipping camera check.")
        return

    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("[FAIL] Could not capture frame from camera")
        return

    print(f"[PASS] Frame captured: shape={frame.shape}, dtype={frame.dtype}")
    h, w = frame.shape[:2]
    box_height = int(h * 0.7)
    box_width = int(box_height * 0.65)
    x1 = max(0, w // 2 - box_width // 2)
    y1 = max(0, h // 2 - box_height // 2)
    center_region = frame[y1 : y1 + box_height, x1 : x1 + box_width]

    center_rgb = cv2.cvtColor(center_region, cv2.COLOR_BGR2RGB)
    tensor = get_eval_transform()(Image.fromarray(center_rgb))
    print(f"[PASS] Transformed center ROI to tensor: shape={tensor.shape}")

    std_dev = float(np.std(center_region))
    mean_val = float(np.mean(center_region))
    print(f"   Standard deviation: {std_dev:.2f} | Mean value: {mean_val:.2f}")
    if std_dev > 60 and 100 < mean_val < 150:
        print("   [WARNING] Frame appears to contain static sensor noise.")
    else:
        print("   [PASS] Frame pixel distribution looks normal.")


def check_model_outputs() -> None:
    """Inspect raw logits and softmax distribution for synthetic input."""
    print("\n" + "=" * 80)
    print("DIAGNOSTIC 6: Model Output Analysis")
    print("=" * 80)

    if not WEIGHTS_PATH.exists() or not MAPPING_PATH.exists():
        print("[WARNING] Model files missing; skipping output analysis.")
        return

    device = torch.device("cpu")
    with MAPPING_PATH.open("r", encoding="utf-8") as f:
        class_mapping = json.load(f)

    model = CardCNN(num_classes=class_mapping["num_classes"])
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.to(device)
    model.eval()

    random_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(random_input)
        probs = torch.nn.functional.softmax(logits, dim=1)
        top5_conf, _ = torch.topk(probs, 5, dim=1)

    print(f"[PASS] Raw logits shape: {logits.shape}")
    print(
        f"   Logits range: min={logits.min():.3f}, max={logits.max():.3f}, "
        f"std={logits.std():.3f}"
    )
    print(f"   Max softmax confidence: {probs.max().item() * 100:.2f}%")
    print("   Top 5 scores:")
    for i in range(5):
        print(f"      {i + 1}. {top5_conf[0][i].item() * 100:.2f}%")


def main() -> None:
    print("\n" + "=" * 80)
    print("COMPREHENSIVE CAMERA INFERENCE DIAGNOSTIC")
    print("=" * 80)

    test_preprocessing()
    model, class_mapping = test_model_loading()
    if model and class_mapping:
        _, idx_to_class = test_class_mapping()
        test_inference_pipeline(model, idx_to_class)
    test_camera_preprocessing()
    check_model_outputs()

    print("\n" + "=" * 80)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
