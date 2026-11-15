"""Download the Cards Image Dataset from Kaggle and record its local path.

Dataset: gpiosenka/cards-image-datasetclassification
- 7,624 training images
- 265 test images
- 265 validation images
- Image size: 224 x 224 x 3 (JPG)
- 53 classes (52 playing cards + 1 joker)
"""

import os
from pathlib import Path

import kagglehub

SCRIPT_DIR = Path(__file__).resolve().parent


def download_dataset():
    """Download the cards dataset via kagglehub and store the path in data/dataset_path.txt."""
    print("Downloading Cards Image Dataset from Kaggle...")
    print("This may take a few minutes depending on your connection speed.")
    print("-" * 60)

    try:
        path = kagglehub.dataset_download("gpiosenka/cards-image-datasetclassification")
        print("\n[PASS] Download completed.")
        print(f"Dataset downloaded to: {path}")

        print("\nDataset Structure:")
        print("-" * 60)
        for root, dirs, _ in os.walk(path):
            print(f"{os.path.basename(root)}/")
            for d in sorted(dirs):
                print(f"  {d}/")
                dir_path = os.path.join(root, d)
                subdirs = [
                    s
                    for s in os.listdir(dir_path)
                    if os.path.isdir(os.path.join(dir_path, s))
                ]
                if subdirs:
                    total_files = sum(
                        len(
                            [
                                f
                                for f in os.listdir(os.path.join(dir_path, subdir))
                                if f.lower().endswith(".jpg")
                            ]
                        )
                        for subdir in subdirs
                    )
                    print(f"    - {len(subdirs)} classes, {total_files} images total")
            break

        data_dir = SCRIPT_DIR / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        ref_file = data_dir / "dataset_path.txt"
        ref_file.write_text(path, encoding="utf-8")
        print(f"\n[PASS] Dataset path saved to: {ref_file}")

        print("\n" + "=" * 60)
        print("Dataset ready to use.")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Run 'python train_cnn_model.py' to train the CNN model")
        print("2. Run 'python diagnostics/quick_model_test.py' to validate weights")

        return path

    except Exception as exc:
        print(f"\n[FAIL] Error downloading dataset: {exc}")
        print("\nTips:")
        print("1. Verify Kaggle API credentials are configured")
        print("2. Documentation: https://www.kaggle.com/docs/api")
        print("3. Place kaggle.json in ~/.kaggle/")
        return None


if __name__ == "__main__":
    download_dataset()
