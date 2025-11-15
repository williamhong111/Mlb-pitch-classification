# ⚾ MLB Pitch Classification from Broadcast Video

A deep learning pipeline that classifies baseball pitch types from broadcast video using a **CNN-LSTM** architecture. The model analyzes the first 16 frames (~0.5 seconds) of a pitch sequence and predicts the pitch type before it reaches the plate.

**Authors:** William Hong, Prakeerth Prasad, Amitha Javare Gowda  
**Course:** MSAI 349 – Machine Learning, Northwestern University  
**Date:** November 2025

---

## Motivation

Pitch classification is a core task in baseball analytics. Current solutions (e.g., MLB Statcast) rely on dedicated radar/tracking hardware installed in stadiums. This project explores whether pitch types can be predicted directly from publicly available broadcast footage using deep learning — a much cheaper and more scalable approach.

---

## Dataset

We use the [MLB-YouTube dataset](https://github.com/piergiaj/mlb-youtube) (Piergiovanni & Ryoo, CVsports 2018), consisting of annotated pitch events from 20 MLB postseason games (2017 season, ~42 hours of footage).

**Processing pipeline:**
1. Downloaded 22 full game videos via `yt-dlp`
2. Cut 599 individual pitch clips using timestamp annotations
3. Extracted 16 uniformly-sampled frames per clip at 224×224 resolution

**Class distribution (599 clips):**

| Pitch Type | Count | Share |
|---|---|---|
| Fastball (FF) | 277 | 46.2% |
| Slider (SL) | 132 | 22.0% |
| Knucklecurve | 67 | 11.2% |
| Sinker (SI) | 55 | 9.2% |
| Curveball (CU) | 41 | 6.8% |
| Changeup (CH) | 27 | 4.5% |

**Split:** 70% train (419) / 15% val (89) / 15% test (91)

> **Note:** The dataset has significant class imbalance — Fastballs alone make up nearly half the data, while Changeups have only 27 samples. This is a known challenge addressed in Future Work.

---

## Model Architecture

### CNN-LSTM (Primary Model)

```
Input: 16 frames × 224×224×3
    ↓
ResNet-18 (pretrained, per-frame) → 16 × 512-dim feature vectors
    ↓
2-layer LSTM (hidden_dim=256, dropout=0.5)
    ↓
FC layers → 6 pitch type classes
```

- **CNN backbone:** ResNet-18 (ImageNet pretrained) extracts spatial features from each frame independently — captures arm angle, ball position, body mechanics
- **LSTM:** Models temporal evolution across the 16-frame sequence — how the pitcher's motion unfolds over ~0.5 seconds
- **Classification head:** Maps final LSTM hidden state to pitch type predictions

### Baseline Models

For comparison, we also trained pixel-level baselines (in `baseline_models/`):
- **Decision Tree** and **Random Forest** on averaged 64×64 frame pixels per clip
- These serve as a sanity check and lower bound

---

## Training Details

| Parameter | Value |
|---|---|
| Optimizer | Adam (lr=1e-4) |
| Loss | CrossEntropyLoss |
| Batch size | 8 |
| Epochs | 25 (best model at epoch 16) |
| Regularization | Dropout 0.5, weight decay 1e-4, data augmentation |
| Hardware | Google Colab Pro, NVIDIA A100 |
| Training time | ~90 minutes |

**Data augmentation:** Random horizontal flip, color jitter, random crop — applied per-frame during training to reduce overfitting.

---

## Results

### CNN-LSTM Performance

| Metric | Value |
|---|---|
| Test Accuracy | **74%** |
| Random Baseline (6 classes) | 16.67% |
| Improvement over baseline | **+57 pp** |

### Key Observations

- **4.4× above random baseline** — the model is learning meaningful pitch patterns from broadcast video alone
- **Fastball + Slider** perform best (these have the most training data and the most visually distinct motions)
- **Changeup is hardest to classify** — likely because changeups are designed to mimic fastball mechanics, making them hard to distinguish visually
- **Class imbalance** is a major challenge — Fastballs make up 46% of data while Changeups have only 27 samples

---

## Project Structure

```
.
├── ML_Project.ipynb              # Main CNN-LSTM training notebook (Colab)
├── README.md
└── baseline_models/
    ├── requirements.txt
    ├── tools/                    # Data pipeline scripts
    │   ├── 00_verify_labels.py       # Clean & validate label CSV
    │   ├── 01_build_labels_from_json.py  # Parse MLB-YouTube JSON → CSV
    │   ├── 02_download_videos.py     # Download YouTube videos
    │   ├── 03_cut_clips.py           # Cut clips from full games
    │   ├── 04_extract_frames.py      # Extract frames from clips
    │   └── 05_build_frame_dataset.py # Build frame-level dataset CSV
    ├── scripts/
    │   ├── train_classification.py   # Baseline training pipeline
    │   └── download_extra_videos.py
    └── src/
        ├── baseline_models.py        # DecisionTree & RandomForest
        ├── data_utils.py             # Data loading utilities
        └── plotting.py               # Visualization helpers
```

---

## How to Run

### Prerequisites
- Python 3.10+
- Google Colab Pro (for CNN-LSTM training with GPU)
- `ffmpeg` and `yt-dlp` installed locally (for data pipeline)

### 1. Data Pipeline (local)

```bash
cd baseline_models

# Install dependencies
pip install -r requirements.txt

# Step 1: Parse MLB-YouTube annotations → labels CSV
python tools/01_build_labels_from_json.py \
    --segmented_json data/mlb-youtube-segmented.json \
    --out_csv data/labels.csv

# Step 2: Verify and clean labels
python tools/00_verify_labels.py --labels_csv data/labels.csv

# Step 3: Download game videos from YouTube
python tools/02_download_videos.py \
    --labels_csv data/labels.csv \
    --out_dir data/raw_videos

# Step 4: Cut individual pitch clips
python tools/03_cut_clips.py \
    --labels_csv data/labels.csv \
    --videos_dir data/raw_videos \
    --out_dir data/clips_mp4

# Step 5: Extract frames from clips
python tools/04_extract_frames.py \
    --clips_dir data/clips_mp4 \
    --out_dir data/frames

# Step 6: Build frame dataset CSV
python tools/05_build_frame_dataset.py \
    --frames_dir data/frames \
    --labels_csv data/labels.csv \
    --out_csv data/frame_dataset.csv
```

### 2. Baseline Models (local)

```bash
python scripts/train_classification.py \
    --frame_csv data/frame_dataset.csv \
    --out_dir results/
```

### 3. CNN-LSTM Training (Colab)

Upload `ML_Project.ipynb` to Google Colab, connect to a GPU runtime, mount your Google Drive with the processed clips, and run all cells.

---

## Future Work

- **More data:** Expand beyond 599 clips — the MLB-YouTube dataset has thousands more annotations across additional seasons
- **Class balancing:** Apply oversampling (SMOTE), class-weighted loss, or focal loss to address the severe imbalance
- **Stronger backbones:** Try ResNet-50, EfficientNet, or Video Transformers (TimeSformer, ViViT) that model spatiotemporal features natively
- **Multi-modal input:** Combine video with pitch speed metadata for a hybrid model
- **Deployment:** Package as a real-time inference API for live broadcast analysis

---

## References

- Piergiovanni, A., & Ryoo, M. S. (2018). *Fine-grained Activity Recognition in Baseball Videos.* CVsports Workshop at CVPR.
- MLB-YouTube Dataset: https://github.com/piergiaj/mlb-youtube
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.

---

## License

This project is for educational purposes. The MLB-YouTube dataset is subject to its original license terms.
