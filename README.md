# Playing Card Recognition (Team Project)

Real-time computer vision system that detects and classifies **53 playing-card classes** (52 standard cards + Joker) at **30 FPS** using a custom PyTorch Convolutional Neural Network (**93.58% validation accuracy**, ~26M parameters).

## Key Results & Validation

- **Validation Accuracy:** **93.58%** across 53 classes (`CardCNN`, trained for 50 epochs at `lr=0.0001`).
- **Real-World Photo Validation:** Evaluated on **~100 real-world card photos** captured under varied lighting and camera angles, achieving **~90% accuracy**.
- **Inference Throughput:** **30 FPS** real-time webcam classification via OpenCV (`camera_simple.py`), supporting both a guided portrait ROI (**Full Frame** mode) and contour-based card detection (**Auto Detect** mode).
- **Automated Diagnostics:** Modular diagnostic suite (`diagnostics/`) verifying preprocessing parity, model weight integrity, class index continuity, and raw logit variance.

## Root-Cause Diagnosis & Accuracy Optimization

Initial experiments yielded only **65.28%** validation accuracy due to noisy merged datasets and an overly aggressive learning rate (`0.001`). Systematic debugging with `diagnostics/diagnose_inference.py`, `diagnostics/quick_model_test.py`, and `diagnostics/test_real_image.py` isolated the bottlenecks:

| Factor | Initial Baseline | Optimized Configuration | Impact |
| :--- | :--- | :--- | :--- |
| **Dataset Quality** | Noisy merged dataset (65.28%) | Curated [Kaggle Cards Dataset](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) | Eliminated label noise & domain mismatch |
| **Learning Rate** | `0.001` | `0.0001` + `ReduceLROnPlateau` | **+28.3% accuracy gain** (65.28% -> 93.58%) |
| **Training Schedule** | 30 epochs | 50 epochs + augmentation (`RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`) | Stronger generalization on angled/real photos |

## Computer Vision & Model Architecture

1. **Image Preprocessing (`model.py` & `camera_simple.py`):**
   - **Contour Detection (Auto Detect Mode):** Grayscale conversion, `5x5` Gaussian blur for noise reduction, adaptive Gaussian thresholding, morphological opening/closing, and bounding-box filtering by frame area ratio (`0.05`–`0.60`), polygon vertex count (`4`–`6`), and card aspect ratio (`0.55`–`1.50`).
   - **Tensor Normalization:** Resize to `224x224` RGB and normalize with ImageNet mean/std (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
2. **CNN Classifier (`CardCNN` in `model.py`):**
   - **Feature Extractor:** 4 convolutional blocks (`3 -> 32 -> 64 -> 128 -> 256` channels), each with `3x3` padding-1 convolutions, `BatchNorm2d`, `ReLU`, and `2x2` `MaxPool2d`, downsampling `224x224` inputs to `256x14x14`.
   - **Classifier Head:** `Dropout(0.5) -> Linear(50176, 512) -> ReLU -> Dropout(0.5) -> Linear(512, 256) -> ReLU -> Linear(256, 53)`.

## Project Structure

```text
playing-card-recognition/
├── model.py                      # Shared CardCNN architecture, transforms, and model loader
├── camera_simple.py              # Real-time OpenCV inference app (30 FPS, Full Frame / Auto Detect)
├── train_cnn_model.py            # Training pipeline with augmentation and LR scheduling
├── download_dataset.py           # Kaggle dataset downloader via kagglehub
├── start.bat                     # Windows quick-start interactive launcher
├── run_camera.bat                # Direct Windows camera launcher
├── requirements.txt              # Python dependencies
├── diagnostics/
│   ├── diagnose_inference.py     # 6-stage pipeline & camera frame diagnostic suite
│   ├── quick_model_test.py       # Weight file & logit distribution sanity check
│   └── test_real_image.py        # Sample validation against dataset images
├── models/
│   ├── class_mapping_cnn.json    # 53-class label-to-index mapping
│   └── cnn_predictions_visualization.png
└── captured_cards/
    └── README.md                 # Documentation for saved camera snapshots
```

## Setup & Usage

```bash
git clone https://github.com/tachhh/playing-card-recognition.git
cd playing-card-recognition

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Download Dataset & Train

```bash
python download_dataset.py
python train_cnn_model.py
```

*(Note: Trained `.pth` weight files exceed GitHub's file-size threshold and are excluded via `.gitignore`. Run `train_cnn_model.py` to generate `models/card_classifier_cnn.pth` locally.)*

### Run Inference & Diagnostics

```bash
# Real-time webcam detection (controls: q=quit, s=save snapshot, f=toggle mode)
python camera_simple.py

# Run diagnostic checks
python diagnostics/quick_model_test.py
python diagnostics/test_real_image.py
python diagnostics/diagnose_inference.py
```

On Windows, you can also double-click `start.bat` or `run_camera.bat`.

## Credits

- **Dataset:** [Cards Image Dataset Classification (Kaggle)](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) by gpiosenka
- **Framework:** PyTorch, torchvision, OpenCV

---

## สรุปภาพรวมโปรเจกต์ (ภาษาไทย)

ระบบรู้จำและจำแนกไพ่ป๊อก 53 ประเภทแบบเรียลไทม์ (30 FPS) ด้วยโมเดล Convolutional Neural Network (PyTorch) ที่พัฒนาขึ้นสำหรับโปรเจกต์รายวิชา Linear Algebra

- **ผลลัพธ์และประสิทธิภาพ:** โมเดล `CardCNN` (~26M พารามิเตอร์) ทำความแม่นยำบนชุดข้อมูล Validation ได้ **93.58%** และจากการทดสอบเพิ่มเติมด้วยภาพถ่ายจริงภายใต้สภาพแสงและมุมกล้องที่หลากหลาย (~100 ภาพ) สามารถจำแนกได้ถูกต้องประมาณ **90%**
- **การวิเคราะห์ปัญหา (Root-Cause Diagnosis):** จากเดิมที่โมเดลมีความแม่นยำเพียง **65.28%** ได้สร้างสคริปต์วินิจฉัยในโฟลเดอร์ `diagnostics/` เพื่อตรวจสอบ Pipeline และพบสาเหตุหลักจากคุณภาพของชุดข้อมูลที่รวมกันและค่า Learning Rate ที่สูงเกินไป (`0.001`) เมื่อเปลี่ยนมาใช้ชุดข้อมูล Kaggle ที่สะอาด ปรับ Learning Rate เป็น `0.0001` และเพิ่มรอบการเทรนเป็น 50 Epochs จึงทำให้ความแม่นยำเพิ่มขึ้นเป็น 93.58%
