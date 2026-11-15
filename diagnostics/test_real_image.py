"""Validate trained CardCNN predictions against sampled dataset images."""

import os
from pathlib import Path
import random
import sys

from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model import get_eval_transform, load_trained_model  # noqa: E402

WEIGHTS_PATH = ROOT_DIR / "models" / "card_classifier_cnn.pth"
MAPPING_PATH = ROOT_DIR / "models" / "class_mapping_cnn.json"
DATASET_PATH_FILE = ROOT_DIR / "data" / "dataset_path.txt"


def main() -> None:
    print("=" * 80)
    print("TEST WITH DATASET IMAGES")
    print("=" * 80)

    if not WEIGHTS_PATH.exists() or not MAPPING_PATH.exists():
        print("[FAIL] Missing model weights or class mapping in models/.")
        print("Run 'python train_cnn_model.py' first.")
        sys.exit(1)

    if not DATASET_PATH_FILE.exists():
        print("[FAIL] data/dataset_path.txt not found.")
        print("Run 'python download_dataset.py' first.")
        sys.exit(1)

    device = torch.device("cpu")
    model, _, idx_to_class = load_trained_model(WEIGHTS_PATH, MAPPING_PATH, device)
    print("Model loaded successfully.")

    dataset_path = Path(DATASET_PATH_FILE.read_text(encoding="utf-8").strip())
    train_path = dataset_path / "train"
    if not train_path.is_dir():
        print(f"[FAIL] Dataset folder not found at {train_path}")
        sys.exit(1)

    print(f"Dataset: {train_path}")
    eval_transform = get_eval_transform()

    classes = sorted(os.listdir(train_path))
    test_classes = random.sample(classes, min(10, len(classes)))

    correct = 0
    total = 0

    for class_name in test_classes:
        class_path = train_path / class_name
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
            top3_conf, top3_idx = torch.topk(probabilities, 3, dim=1)

        predicted_class = idx_to_class[predicted.item()]
        confidence_score = confidence.item() * 100
        is_correct = predicted_class == class_name
        if is_correct:
            correct += 1
        total += 1

        status = "PASS" if is_correct else "FAIL"
        print(f"\n[{status}] Image: {img_name[:30]}")
        print(f"   True:       {class_name}")
        print(f"   Predicted:  {predicted_class}")
        print(f"   Confidence: {confidence_score:.2f}%")
        print("   Top 3:")
        for i in range(3):
            pred_class = idx_to_class[top3_idx[0][i].item()]
            pred_conf = top3_conf[0][i].item() * 100
            marker = " <--" if pred_class == class_name else ""
            print(f"      {i + 1}. {pred_class}: {pred_conf:.2f}%{marker}")

    print("\n" + "=" * 80)
    if total > 0:
        print(f"RESULTS: {correct}/{total} correct ({100 * correct / total:.1f}% accuracy)")
    print("=" * 80)


if __name__ == "__main__":
    main()
