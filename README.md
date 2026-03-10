<img src="https://capsule-render.vercel.app/api?type=waving&color=0:006A4E,50:F42A41,100:006A4E&height=200&text=Bangladeshi%20Taka%20Note%20Detection&fontSize=28&fontColor=ffffff&animation=twinkling&fontAlignY=60&desc=Real-Time%20Currency%20Recognition%20using%20YOLOv11&descSize=16&descAlignY=78&descAlign=50" width="100%"/>

<h1 align="center">🇧🇩 Bangladeshi Taka Note Detection Using YOLOv11</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv11n-Ultralytics-FF6B35?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Roboflow-Dataset-6706CE?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/Google%20Colab-GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/mAP%400.50-97.16%25-006A4E?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/mAP%400.50%3A0.95-93.49%25-006A4E?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Precision-96.82%25-F42A41?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Recall-95.89%25-F42A41?style=for-the-badge"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Epochs-100-1a237e?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Classes-11%20Denominations-1a237e?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Author-MH--SHUVO20-F42A41?style=for-the-badge&logo=github"/>
</p>

<br/>

> **Designed, developed, and owned by [MD. MEHEDI HASAN SHUVO](https://github.com/MH-SHUVO20)**

A complete end-to-end **object detection** project that fine-tunes **YOLOv11n** to detect and classify all 11 denominations of **Bangladeshi Taka** — banknotes and coins — with **97.16% mAP@0.50** across real-world images collected under diverse backgrounds, lighting, orientation, and scale conditions.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Libraries Used](#-libraries-used)
- [Project Structure](#-project-structure)
- [Model Architecture](#-model-architecture)
- [Training Configuration](#-training-configuration)
- [Results & Performance](#-results--performance)
- [Key Findings](#-key-findings)
- [Getting Started](#-getting-started)
- [License](#-license)
- [Author](#-author)

---

## 🎯 Project Overview

This project builds a **real-time Bangladeshi currency detection system** using the state-of-the-art **YOLOv11n** (nano) object detection architecture. The complete pipeline covers:

1. **Data Collection** — images sourced online and captured by mobile camera
2. **Annotation** — bounding boxes labeled via Roboflow for all 11 denominations
3. **Augmentation & Preprocessing** — handled via Roboflow v24 pipeline
4. **Model Fine-tuning** — YOLOv11n pretrained on COCO, fine-tuned on custom Taka dataset
5. **Evaluation** — quantitative metrics + visual inference on test and raw real-world images

**Objective:** Achieve high-accuracy, real-time detection of all circulating Bangladeshi Taka denominations — including both banknotes and coins — in a model lightweight enough for edge and mobile deployment.

**Core Questions Explored:**

- How accurately can a nano-scale YOLOv11n detect 11 denominations of Bangladeshi currency?
- What performance gain does fine-tuning provide over a pretrained-only COCO baseline?
- How does the model generalize to raw, unannotated real-world images not seen during training?
- Which denominations are hardest to detect and why?

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Dataset Name** | Bangladeshi Taka Note Detection Dataset |
| **Version** | v24 — Final Dataset (YOLOv11 format) |
| **Source** | Roboflow |
| **Download (Google Drive)** | [📥 Click here to download](https://drive.google.com/drive/folders/1NU9JSeop2A2q5DooCTOYtzMBsnJ-3V1H?usp=sharing) |
| **Data Collection** | Online sources + mobile camera captures |
| **Total Raw Images** | ~1,490 images |
| **Annotation Tool** | Roboflow (bounding box annotations) |
| **Annotation Format** | YOLO `.txt` — normalized `[x_center, y_center, width, height]` |
| **Training Image Size** | 640 × 640 px |
| **Number of Classes** | 11 |
| **Task Type** | Supervised Object Detection |

**Dataset Splits (post-augmentation):**

| Split | Images | Purpose |
|:---:|:---:|---|
| Train | 2,641+ | Model parameter learning |
| Valid | Included | Hyperparameter monitoring & early stopping |
| Test | 349 | Final unbiased evaluation |

**Class Labels & Raw Image Counts:**

| # | Class | Denomination | Raw Images | Annotated Instances (Train) |
|:---:|:---:|---|:---:|:---:|
| 0 | `1000_Tk` | 1000 Taka Note | 155 | 327 |
| 1 | `100_Tk` | 100 Taka Note | 150 | 321 |
| 2 | `10_Tk` | 10 Taka Note | 158 | 296 |
| 3 | `200_Tk` | 200 Taka Note | 153 | 285 |
| 4 | `20_Tk` | 20 Taka Note | 157 | 288 |
| 5 | `2_Tk` | 2 Taka Note | 149 | 270 |
| 6 | `2_Tk_Coin` | 2 Taka Coin | 54 | 108 |
| 7 | `500_Tk` | 500 Taka Note | 161 | 321 |
| 8 | `50_Tk` | 50 Taka Note | 157 | 297 |
| 9 | `5_Tk` | 5 Taka Note | 126 | 264 |
| 10 | `5_Tk_Coin` | 5 Taka Coin | 70 | 144 |

**Preprocessing & Augmentation Pipeline:**

| Step | Operation | Detail |
|---|---|---|
| Resize | Uniform image size | All images → 640 × 640 px |
| Normalization | Pixel scaling | `[0, 255]` → `[0.0, 1.0]` |
| Flip | Horizontal & vertical mirror | Increases pose diversity |
| Rotation | Random angle shift | Handles tilted captures |
| Brightness/Contrast | Random jitter | Simulates varied lighting |
| Mosaic | 4-image grid composition | Improves small-object detection |
| Format | YOLO `.txt` labels | Normalized bounding box coordinates |

---

## 📦 Libraries Used

| Library | Version | Purpose |
|---|---|---|
| `ultralytics` | Latest | YOLOv11 training, inference, evaluation |
| `torch` / `torchvision` | 2.x | PyTorch deep learning backend |
| `opencv-python` | ≥ 4.8 | Image loading and processing |
| `matplotlib` | ≥ 3.7 | Training curve & inference visualization |
| `Pillow` | ≥ 10.0 | Image I/O operations |
| `numpy` | ≥ 1.24 | Numerical array computations |
| `pandas` | ≥ 2.0 | Dataset statistics, CSV metrics parsing |
| `zipfile` / `os` | stdlib | Dataset extraction, file system ops |

**Runtime & IDE:**

| Tool | Version | Purpose |
|---|---|---|
| `python` | 3.12+ | Runtime environment |
| `jupyter` | Latest | Interactive development (Colab/local) |

---

## 📁 Project Structure

```
Bangladeshi_Taka_Note_Detection_Using_YOLOv11/
│
├── Bangladeshi_Taka_Note_Detection_Using_YOLOv11.ipynb     ← Main Notebook
│
├── Bangladeshi Taka Note Detection/                         ← Extracted Dataset
│   ├── train/
│   │   ├── images/                                          ← Augmented training images
│   │   └── labels/                                          ← YOLO format .txt annotations
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml                                            ← YOLO dataset config
│
├── runs/detect/
│   └── Bangladeshi Taka Note Detector/
│       ├── weights/
│       │   ├── best.pt                                      ← Best checkpoint (Epoch 54)
│       │   └── last.pt                                      ← Final checkpoint (Epoch 100)
│       ├── results.csv                                      ← Full 100-epoch training log
│       ├── results.png                                      ← Loss & metric curves
│       ├── confusion_matrix.png
│       ├── confusion_matrix_normalized.png
│       ├── BoxP_curve.png                                   ← Precision-Confidence
│       ├── BoxR_curve.png                                   ← Recall-Confidence
│       ├── BoxPR_curve.png                                  ← Precision-Recall
│       ├── BoxF1_curve.png                                  ← F1-Confidence
│       └── labels.jpg                                       ← Class distribution chart
│
├── README.md                                                ← Project Documentation
└── LICENSE                                                  ← MIT License
```

**Notebook Sections:**

| Section | Title |
|:---:|---|
| 1 | Dataset Collection & Class Distribution |
| 2 | Data Annotation & Dataset Preparation |
| 3 | Pretrained YOLOv11n Baseline Inference |
| 4 | Fine-tuning YOLOv11n on Taka Dataset (100 epochs) |
| 5 | Inference on 50 Annotated Test Images |
| 6 | Inference on 40 Raw Real-World Images |

---

## 🏗️ Model Architecture

**Base Model:** `yolo11n.pt` — YOLOv11 Nano (COCO pretrained)
**Framework:** Ultralytics YOLOv11
**Strategy:** Transfer Learning — COCO weights fine-tuned on custom 11-class Taka dataset

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Input Layer          →  640 × 640 × 3  (RGB image)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Backbone (C3k2)      →  Deep hierarchical feature extraction
                           Extracts edges → textures → objects
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Neck (PAN-FPN)       →  Feature Pyramid Network
                           Fuses P3 (small), P4 (med), P5 (large)
                           Multi-scale detection capability
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Head (Decoupled)     →  Anchor-free detection head
                           Separate cls + reg branches
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Output               →  Bounding boxes + confidence scores
                           11 class probabilities per detection
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

**Why YOLOv11n?**

| Property | Detail |
|---|---|
| **Parameters** | ~2.6M — ultra-lightweight |
| **Speed** | Real-time inference on GPU & CPU |
| **Accuracy** | Strong mAP via transfer learning even on small datasets |
| **Anchor-free** | No manual anchor box configuration |
| **Pretrained** | COCO-pretrained — rich general visual features from day 1 |
| **Deployment** | Suitable for edge, mobile, and Raspberry Pi |

---

## ⚙️ Training Configuration

| Setting | Value |
|---|---|
| **Base Weights** | `yolo11n.pt` (COCO pretrained) |
| **Total Epochs** | 100 |
| **Image Size** | 640 × 640 px |
| **Batch Size** | 16 |
| **Optimizer** | AdamW (auto) |
| **Learning Rate Schedule** | Cosine decay |
| **Device** | GPU — NVIDIA T4 (Google Colab) |
| **Confidence Threshold (Inference)** | 0.25 |
| **Experiment Name** | `Bangladeshi Taka Note Detector` |
| **Best Checkpoint** | `best.pt` (saved at epoch 54) |
| **Final Checkpoint** | `last.pt` (epoch 100) |
| **Total Training Time** | ~94 minutes (~56 sec/epoch) |

---

## 📈 Results & Performance

### 🥇 Best Model — `best.pt` (Epoch 54)

<p align="center">
  <img src="https://img.shields.io/badge/mAP%400.50-97.16%25-006A4E?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/mAP%400.50%3A0.95-93.49%25-006A4E?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/Precision-96.82%25-F42A41?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/Recall-95.89%25-F42A41?style=for-the-badge&logoColor=white"/>
</p>

| Metric | Value |
|---|:---:|
| **Precision** | **96.82%** |
| **Recall** | **95.89%** |
| **mAP@0.50** | **97.16%** |
| **mAP@0.50:0.95** | **93.49%** |

---

### 📉 Training Progress — Selected Epochs

| Epoch | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | Train Box Loss | Val Box Loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 28.87% | 64.00% | 48.39% | 38.83% | 0.3628 | 0.5702 |
| 5 | 76.95% | 89.25% | 88.49% | 83.16% | 0.1970 | 0.3178 |
| 10 | 80.48% | 89.27% | 90.35% | 83.25% | 0.1622 | 0.4072 |
| 20 | 91.20% | 88.46% | 93.14% | 88.62% | 0.1372 | 0.3361 |
| 25 | 94.33% | 93.17% | 95.52% | 92.91% | 0.1267 | 0.3004 |
| 40 | 94.25% | 94.52% | 95.36% | 91.22% | 0.1134 | 0.2870 |
| **54** ⭐ | **96.82%** | **95.89%** | **97.16%** | **93.49%** | **0.0978** | **0.2823** |
| 75 | 94.11% | 96.18% | 94.49% | 92.79% | 0.0818 | 0.2642 |
| 90 | 94.66% | 96.00% | 93.63% | 92.64% | 0.0716 | 0.2131 |
| 100 | 96.11% | 94.59% | 94.14% | 92.23% | 0.0423 | 0.2451 |

---

### 🔬 Final Epoch (100) — Loss Summary

| Loss | Train | Validation |
|---|:---:|:---:|
| **Box Loss** | 0.0423 | 0.2451 |
| **Cls Loss** | 0.0604 | 0.3075 |
| **DFL Loss** | 0.9069 | 0.3992 |

> All three training losses converged cleanly without divergence across 100 epochs. Validation losses plateaued stably, confirming no significant overfitting.

---

### 🎯 Per-Class Detection Accuracy (Normalized Confusion Matrix)

| Class | Denomination | Test Accuracy |
|---|---|:---:|
| `1000_Tk` | 1000 Taka Note | **100%** |
| `10_Tk` | 10 Taka Note | **100%** |
| `200_Tk` | 200 Taka Note | **100%** |
| `2_Tk` | 2 Taka Note | **100%** |
| `500_Tk` | 500 Taka Note | **100%** |
| `50_Tk` | 50 Taka Note | **100%** |
| `5_Tk` | 5 Taka Note | **100%** |
| `20_Tk` | 20 Taka Note | **98%** |
| `100_Tk` | 100 Taka Note | **96%** |
| `2_Tk_Coin` | 2 Taka Coin | **86%** |
| `5_Tk_Coin` | 5 Taka Coin | **82%** |

> Coin classes scored lower due to limited training data (2_Tk_Coin: 54 raw images, 5_Tk_Coin: 70 raw images). All banknote classes achieved ≥96% accuracy.

<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/confusion_matrix_normalized.png" width="48%" alt="Normalized Confusion Matrix"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/confusion_matrix.png" width="48%" alt="Confusion Matrix"/>
</p>

---

### 📊 Curve Highlights

| Curve | Peak Performance |
|---|:---:|
| **Precision-Confidence** | **0.99** @ confidence 1.0 (all classes) |
| **Recall-Confidence** | **0.97** @ confidence 0.0 (all classes) |

**Training Loss & Metric Curves (100 Epochs):**

<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/results.png" width="100%" alt="Training Results"/>
</p>

**Precision-Confidence &nbsp;|&nbsp; Recall-Confidence &nbsp;|&nbsp; Precision-Recall &nbsp;|&nbsp; F1-Confidence:**

<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/BoxP_curve.png" width="48%" alt="Precision-Confidence Curve"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/BoxR_curve.png" width="48%" alt="Recall-Confidence Curve"/>
</p>
<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/BoxPR_curve.png" width="48%" alt="Precision-Recall Curve"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/Trainig%20logs/BoxF1_curve.png" width="48%" alt="F1-Confidence Curve"/>
</p>

---

### 🆚 Pretrained Baseline vs. Fine-tuned

| Model | Weights | Currency Detection |
|---|---|:---:|
| Pretrained only | `yolo11n.pt` (COCO) | ❌ 0% — no Taka classes |
| **Fine-tuned** | **`best.pt`** (Epoch 54) | **✅ 97.16% mAP@0.50** |

---

### 🖼️ Inference Summary

| Test Set | Images | Result |
|---|:---:|---|
| Annotated test split | 50 random images | Precise bounding boxes with correct denomination labels |
| Raw real-world images | 40 mobile camera images | Strong detection across varied backgrounds, angles & lighting |

**Prediction Results Overview:**

<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/prediction%20results.png" width="100%" alt="Prediction Results Summary"/>
</p>

**Sample Detections — One Per Denomination:**

<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/1000_tk-120-_jpg.rf.67796b6ee3232eacf6719ee6c3b11ad1.jpg" width="30%" alt="1000 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/500_tk-35-_jpg.rf.6bde8add466b29ddd71a261f03bad866.jpg" width="30%" alt="500 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/200_tk-101-_jpg.rf.2537ba31e99b6f234322cbbe9f0d0243.jpg" width="30%" alt="200 Taka"/>
</p>
<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/100_tk-10-_jpg.rf.e3200185c625b5fc8345ba09010db3c0.jpg" width="30%" alt="100 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/50_tk-113-_jpg.rf.c11b5518ad5105cae677d6e06259da7d.jpg" width="30%" alt="50 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/20_tk-122-_jpg.rf.6d14458d3db64ef024ddee9c23d62062.jpg" width="30%" alt="20 Taka"/>
</p>
<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/10_tk-108-_jpg.rf.450653e1e944c1db210705b17ca4c67f.jpg" width="30%" alt="10 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/5_tk-114-_jpg.rf.d7a99e98be71c4300182f97919022cc5.jpg" width="30%" alt="5 Taka"/>
  &nbsp;
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/2_tk-126-_jpg.rf.de2638d0d8bf37c2f145aa39da4262af.jpg" width="30%" alt="2 Taka"/>
</p>
<p align="center">
  <img src="Project_Bangladeshi_Taka_Note_Detection_Using_YOLOv11/prediction%20results/2-and-5-1-_jpeg_jpg.rf.1d84f815ec7a06f13f0ed915404669dc.jpg" width="30%" alt="2 & 5 Taka Coins"/>
</p>

---

## 💡 Key Findings

1. **97.16% mAP@0.50** at epoch 54 — outstanding performance for a **nano-scale model** (~2.6M parameters) trained on only ~1,490 raw images.
2. **7 of 11 classes hit 100% detection accuracy** on the test set — every banknote from 2 Taka to 1000 Taka detected perfectly (except 20_Tk at 98% and 100_Tk at 96%).
3. **Coin classes are the hardest** — `2_Tk_Coin` (86%) and `5_Tk_Coin` (82%) are limited by their small training set (54 and 70 images). More coin images would push these to 95%+.
4. **Transfer learning accelerated convergence dramatically** — mAP@0.50 went from 48% at epoch 1 → over 90% by epoch 10, thanks to COCO pretrained features.
5. **Training losses converged cleanly over 100 epochs:**
   - Box loss: `0.363` → `0.042` (88% reduction)
   - Cls loss: `3.027` → `0.060` (98% reduction)
   - DFL loss: `1.097` → `0.907` (stable)
6. **No significant overfitting** — validation box loss stabilized at ~0.22–0.28 after epoch 50. The gap between train loss and val loss is healthy and expected.
7. **Precision peaks at 0.99** on high-confidence detections — when the model is confident, it is almost always correct.
8. **Recall stays at 0.97** at low confidence — the model misses very few true Taka instances.
9. **Real-world generalization confirmed** — inference on 40 raw, unannotated mobile camera images produced accurate detections with correct labels and tight bounding boxes.
10. **Edge-deployable** — YOLOv11n's lightness makes this model viable for mobile apps and embedded systems for accessibility (e.g., visually impaired currency identification).

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install ultralytics roboflow matplotlib pandas pillow numpy
```

### Dataset Setup

Click the badge below to open the Google Drive folder, then download the dataset zip file:

<p>
  <a href="https://drive.google.com/drive/folders/1NU9JSeop2A2q5DooCTOYtzMBsnJ-3V1H?usp=sharing">
    <img src="https://img.shields.io/badge/Google%20Drive-Dataset%20Download-4285F4?style=for-the-badge&logo=googledrive&logoColor=white" alt="Google Drive Dataset"/>
  </a>
</p>

1. Open the Drive folder → download the zip file named:
   ```
   Bangladeshi Taka Note Detection Dataset.v24-final-dataset.yolov11.zip
   ```
2. Place the zip in your project root (or `/content/` on Colab).
3. The notebook will extract it automatically.

### Run on Google Colab *(Recommended)*

> Free GPU — no local setup required.

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload the `.ipynb` file → **File → Upload notebook**
3. Upload the dataset zip to `/content/`
4. Enable GPU: **Runtime → Change runtime type → T4 GPU**
5. Run all cells → **Runtime → Run all**

### Run Locally

```bash
# Clone the repository
git clone https://github.com/MH-SHUVO20/Bangladeshi-Taka-Note-Detection-Using-YOLOv11

# Navigate to the project folder
cd Bangladeshi_Taka_Note_Detection_Using_YOLOv11

# Launch Jupyter Notebook
jupyter notebook "Bangladeshi_Taka_Note_Detection_Using_YOLOv11.ipynb"
```

### Quick Inference with Trained Weights

```python
from ultralytics import YOLO

# Load the best fine-tuned model
model = YOLO("runs/detect/Bangladeshi Taka Note Detector/weights/best.pt")

# Predict on a single image
results = model.predict(source="your_taka_image.jpg", conf=0.25, save=True)

# Predict on a folder of images
results = model.predict(source="path/to/images/", conf=0.25, save=True)
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

<p align="center">
  <a href="https://github.com/MH-SHUVO20/Bangladeshi-Taka-Note-Detection-Using-YOLOv11/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License"/>
  </a>
</p>

---

## 👤 Author

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:006A4E,50:1a5276,100:F42A41&height=130&text=MD.%20MEHEDI%20HASAN%20SHUVO&fontSize=26&fontColor=ffffff&animation=fadeIn&fontAlignY=70" width="100%"/>

<br/>

<p align="center">
  <a href="https://github.com/MH-SHUVO20">
    <img src="https://avatars.githubusercontent.com/u/125986989?v=4" width="120px" style="border-radius:50%" alt="MH-SHUVO20"/>
  </a>
  <br/><br/>
  <b>MD. MEHEDI HASAN SHUVO</b>
  <br/><br/>
  <a href="https://github.com/MH-SHUVO20">
    <img src="https://img.shields.io/badge/GitHub-MH--SHUVO20-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
  &nbsp;
  <img src="https://komarev.com/ghpvc/?username=MH-SHUVO20&style=for-the-badge&color=F42A41&label=PROFILE+VIEWS" alt="Profile Views"/>
</p>

<br/>

<table align="center">
  <tr><th>Field</th><th>Details</th></tr>
  <tr><td align="center">🧑 <b>Full Name</b></td><td align="center">MD. MEHEDI HASAN SHUVO</td></tr>
  <tr><td align="center">🐙 <b>GitHub</b></td><td align="center"><a href="https://github.com/MH-SHUVO20">@MH-SHUVO20</a></td></tr>
  <tr><td align="center">🎯 <b>Role</b></td><td align="center">Project Creator & Owner</td></tr>
  <tr><td align="center">🔬 <b>Domain</b></td><td align="center">Computer Vision / Object Detection</td></tr>
  <tr><td align="center">🛠️ <b>Stack</b></td><td align="center">Python · YOLOv11 · Ultralytics · Roboflow · PyTorch · Colab</td></tr>
  <tr><td align="center">📅 <b>Year</b></td><td align="center">2026</td></tr>
  <tr><td align="center">💻 <b>Platform</b></td><td align="center">Google Colab (T4 GPU) / Jupyter Notebook</td></tr>
  <tr><td align="center">🇧🇩 <b>Focus</b></td><td align="center">Bangladeshi Currency Recognition</td></tr>
  <tr><td align="center">🏆 <b>Best Result</b></td><td align="center">97.16% mAP@0.50 — Epoch 54</td></tr>
</table>

<br/>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&pause=1000&color=F42A41&center=true&vCenter=true&width=720&lines=YOLOv11+%7C+Object+Detection+%7C+Computer+Vision%3BBangladeshi+Taka+%7C+11+Denominations+%7C+97.16%25+mAP%3B100%25+Accuracy+on+7+of+11+Currency+Classes%3BProject+by+MD.+MEHEDI+HASAN+SHUVO" alt="Typing SVG"/>
</p>

<br/>

<p align="center">
  <img src="https://streak-stats.demolab.com?user=MH-SHUVO20&theme=dark&hide_border=true&background=0D1117&ring=F42A41&fire=ff6b6b&currStreakLabel=006A4E" alt="GitHub Streak"/>
</p>

<br/>

> 💬 *"Teaching a machine to recognize the currency of Bangladesh — one bounding box at a time — is a small step toward building intelligent, accessible systems for real people."*
> — **MD. MEHEDI HASAN SHUVO**

---

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:F42A41,50:1a5276,100:006A4E&height=120&section=footer" width="100%"/>

<p align="center">
  ⭐ If this project helped you, please give it a <strong>star</strong> on GitHub!<br/><br/>
  <strong>Made with ❤️ for Bangladesh — by MD. MEHEDI HASAN SHUVO — 2026</strong>
</p>
