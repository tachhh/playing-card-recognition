"""Quick sanity test for CardCNN model weights and logit variance."""

import json
from pathlib import Path
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model import CardCNN  # noqa: E402

WEIGHTS_PATH = ROOT_DIR / "models" / "card_classifier_cnn.pth"
MAPPING_PATH = ROOT_DIR / "models" / "class_mapping_cnn.json"


def main() -> None:
    print("=" * 80)
    print("QUICK MODEL TEST")
    print("=" * 80)

    if not WEIGHTS_PATH.exists():
        print(f"[FAIL] Model file not found at {WEIGHTS_PATH}")
        print("\nSolution: Train the model first:")
        print("   python train_cnn_model.py")
        sys.exit(1)

    model_size = WEIGHTS_PATH.stat().st_size / (1024 * 1024)
    print(f"\nModel file: {WEIGHTS_PATH}")
    print(f"   Size: {model_size:.2f} MB")
    if model_size < 50:
        print("   [WARNING] Model file is smaller than expected (~100-105 MB).")
    else:
        print("   [PASS] Model file size looks healthy.")

    with MAPPING_PATH.open("r", encoding="utf-8") as f:
        class_mapping = json.load(f)

    num_classes = class_mapping["num_classes"]
    print(f"   Number of classes: {num_classes}")

    device = torch.device("cpu")
    model = CardCNN(num_classes=num_classes)
    try:
        state_dict = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(state_dict)
        print("   [PASS] Model loaded successfully")
    except Exception as exc:
        print(f"   [FAIL] Error loading model: {exc}")
        sys.exit(1)

    model.to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")

    print("\nTesting forward pass with 5 random inputs...")
    print("-" * 80)
    confidence_scores = []

    for i in range(5):
        random_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            logits = model(random_input)
            probabilities = torch.nn.functional.softmax(logits, dim=1)
            confidence, _ = torch.max(probabilities, 1)
            conf_percent = confidence.item() * 100
            confidence_scores.append(conf_percent)
            top3_conf, top3_idx = torch.topk(probabilities, 3, dim=1)

        print(f"\nTest {i + 1}: Max confidence = {conf_percent:.2f}%")
        for j in range(3):
            print(
                f"   {j + 1}. Class {top3_idx[0][j].item()}: "
                f"{top3_conf[0][j].item() * 100:.2f}%"
            )

    avg_confidence = sum(confidence_scores) / len(confidence_scores)
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"Average max confidence: {avg_confidence:.2f}%")
    print(f"Highest confidence:     {max(confidence_scores):.2f}%")
    print(f"Lowest confidence:      {min(confidence_scores):.2f}%")

    with torch.no_grad():
        logits = model(torch.randn(1, 3, 224, 224))
        logits_std = logits.std().item()
        print(f"\nLogits mean: {logits.mean().item():.3f} | std: {logits_std:.3f}")
        if logits_std >= 1.0:
            print("[PASS] Logits distribution looks healthy.")
        else:
            print("[WARNING] Low logits variance; verify training convergence.")


if __name__ == "__main__":
    main()
