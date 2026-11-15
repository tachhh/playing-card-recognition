"""Training script for the 53-class CardCNN classifier."""

from datetime import datetime
import json
import os
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from model import CardCNN, get_eval_transform

SCRIPT_DIR = Path(__file__).resolve().parent


class CardImageDataset(Dataset):
    """Image dataset reading class folders from disk."""

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(
            d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))
        )
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.samples = []
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append(
                        (os.path.join(cls_path, img_name), self.class_to_idx[cls])
                    )

        print(f"Loaded {len(self.samples)} images from {len(self.classes)} classes")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def train_cnn_model(
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.0001,
    device: str = "auto",
):
    """Train CardCNN with Adam + ReduceLROnPlateau and save the best checkpoint."""
    print("CNN Card Classifier Training")
    print("=" * 70)

    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ref_file = SCRIPT_DIR / "data" / "dataset_path.txt"
    if not ref_file.exists():
        print("Dataset path file not found. Run 'python download_dataset.py' first.")
        return None

    dataset_path = ref_file.read_text(encoding="utf-8").strip()
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at: {dataset_path}")
        print("Run: python download_dataset.py")
        return None

    print(f"Dataset: {dataset_path}\n")

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    valid_transform = get_eval_transform()

    print("Loading datasets...")
    train_dataset = CardImageDataset(
        os.path.join(dataset_path, "train"), transform=train_transform
    )
    valid_dataset = CardImageDataset(
        os.path.join(dataset_path, "valid"), transform=valid_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    num_classes = len(train_dataset.classes)
    print("\nModel Configuration:")
    print("   Architecture: Convolutional Neural Network (CardCNN)")
    print("   Input size: 224x224x3 (RGB images)")
    print(f"   Number of classes: {num_classes}")
    print(f"   Batch size: {batch_size}")
    print(f"   Learning rate: {learning_rate}")
    print(f"   Epochs: {num_epochs}\n")

    model = CardCNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}\n")

    best_valid_acc = 0.0
    train_history = {
        "train_loss": [],
        "train_acc": [],
        "valid_loss": [],
        "valid_acc": [],
    }
    models_dir = SCRIPT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Starting training...")
    print("=" * 70)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]")
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            train_pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100 * train_correct / train_total:.2f}%",
                }
            )

        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total

        model.eval()
        valid_loss = 0.0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():
            valid_pbar = tqdm(valid_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Valid]")
            for images, labels in valid_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                valid_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                valid_total += labels.size(0)
                valid_correct += (predicted == labels).sum().item()

                valid_pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "acc": f"{100 * valid_correct / valid_total:.2f}%",
                    }
                )

        valid_loss /= len(valid_loader)
        valid_acc = 100 * valid_correct / valid_total
        scheduler.step(valid_acc)

        train_history["train_loss"].append(train_loss)
        train_history["train_acc"].append(train_acc)
        train_history["valid_loss"].append(valid_loss)
        train_history["valid_acc"].append(valid_acc)

        print(f"\nEpoch {epoch + 1}/{num_epochs} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc:.2f}%")

        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            torch.save(model.state_dict(), models_dir / "card_classifier_cnn.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_valid_acc": best_valid_acc,
                    "num_classes": num_classes,
                },
                models_dir / "card_classifier_cnn_full.pth",
            )
            print(f"  New best model saved (Accuracy: {best_valid_acc:.2f}%)")

        print("-" * 70)

    history_file = models_dir / (
        f"training_history_cnn_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    with history_file.open("w", encoding="utf-8") as f:
        json.dump(train_history, f, indent=2)

    class_mapping = {
        "classes": train_dataset.classes,
        "class_to_idx": train_dataset.class_to_idx,
        "num_classes": num_classes,
    }
    with (models_dir / "class_mapping_cnn.json").open("w", encoding="utf-8") as f:
        json.dump(class_mapping, f, indent=2)

    print("\n" + "=" * 70)
    print("Training Complete")
    print("=" * 70)
    print(f"Best validation accuracy: {best_valid_acc:.2f}%")
    print("Model saved to: models/card_classifier_cnn.pth")
    print(f"Training history saved to: {history_file}")
    print("Class mapping saved to: models/class_mapping_cnn.json")
    print("\nNext step: Run 'python diagnostics/test_real_image.py'")

    return model, train_history, best_valid_acc


if __name__ == "__main__":
    # Learning rate 0.0001 with 50 epochs avoids oscillation seen at 0.001.
    train_cnn_model(num_epochs=50, batch_size=32, learning_rate=0.0001)
