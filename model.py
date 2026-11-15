"""Shared CNN model architecture and preprocessing utilities for playing card recognition."""

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = (224, 224)


class CardCNN(nn.Module):
    """4-block Convolutional Neural Network for 53-class playing card classification."""

    def __init__(self, num_classes: int = 53):
        super().__init__()

        self.conv_layers = nn.Sequential(
            # Block 1: 3 -> 32 channels (224 -> 112)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Block 2: 32 -> 64 channels (112 -> 56)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Block 3: 64 -> 128 channels (56 -> 28)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Block 4: 128 -> 256 channels (28 -> 14)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.fc_layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc_layers(x)


def get_eval_transform() -> transforms.Compose:
    """Return the deterministic preprocessing transform used for validation and inference."""
    return transforms.Compose(
        [
            transforms.Resize(DEFAULT_IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_class_mapping(mapping_path: Path) -> Tuple[dict, Dict[int, str]]:
    """Load class mapping JSON and build index-to-label lookup."""
    with Path(mapping_path).open("r", encoding="utf-8") as f:
        class_mapping = json.load(f)
    class_to_idx = class_mapping["class_to_idx"]
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    return class_mapping, idx_to_class


def load_trained_model(
    weights_path: Path,
    mapping_path: Path,
    device: torch.device,
) -> Tuple[CardCNN, dict, Dict[int, str]]:
    """Load trained CardCNN weights and class mapping onto the target device."""
    class_mapping, idx_to_class = load_class_mapping(mapping_path)
    num_classes = class_mapping["num_classes"]

    model = CardCNN(num_classes=num_classes)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, class_mapping, idx_to_class
