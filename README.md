
# Real-Time School Violence Detection Using Lightweight Multimodal Video Understanding

---

## 📌 Overview

This project implements an end-to-end, privacy-preserving, lightweight multimodal framework for real-time school violence detection in surveillance video streams. By integrating visual context (RGB), human body dynamics (Pose), and geometric spatial relationships (Interaction), the system delivers continuous risk assessment ($\text{risk}_t \in [0, 1]$) with temporal smoothing to minimize false alarms while maintaining low latency suitable for edge deployment.

---

## 🏗️ System Architecture & Multimodal Pipeline

```
                              ┌───────────────────────────────┐
                              │    Input Frame Buffer (W_t)   │
                              └───────────────┬───────────────┘
                                              │
              ┌───────────────────────────────┼───────────────────────────────┐
              ▼                               ▼                               ▼
    ┌───────────────────┐           ┌───────────────────┐           ┌───────────────────┐
    │    RGB Stream     │           │    Pose Stream    │           │ Interaction Stream│
    │  (MoViNet Model)  │           │ (RTMO/PoseLSTM)   │           │(ByteTrack+Geom.)  │
    └─────────┬─────────┘           └─────────┬─────────┘           └─────────┬─────────┘
              │ score_rgb                     │ score_pose, pose_conf         │ score_interaction
              └───────────────────────┬───────┴───────────────────────────────┘
                                      ▼
                        ┌───────────────────────────┐
                        │    Gated Late Fusion      │  w_rgb = 7.9172
                        │    decision_engine.py     │  w_pose = 7.4938
                        └─────────────┬─────────────┘  w_interaction = -4.5487
                                      │ risk_t         b = -3.0940
                                      ▼
                        ┌───────────────────────────┐
                        │ Temporal EMA & Counter K  │
                        └─────────────┬─────────────┘
                                      │ alert_t
                                      ▼
                        ┌───────────────────────────┐
                        │   Streamlit UI & Alert    │
                        └───────────────────────────┘

```

---

## 🗂️ Directory Structure

```plaintext
school-violence-detection/
├── config.yaml                    # System thresholds, fusion weights, EMA alpha, K counter
├── configs/
│   └── preprocess_config.py      # Dataset sources, target FPS (15), resolution (224), RTMO settings
├── data/
│   ├── metadata/
│   │   └── metadata.csv           # Master dataset metadata (Appendix A.1 compliant)
│   ├── mock_poses/               # Sample skeleton arrays for testing (.npy)
│   └── suspicious_clips/          # Auto-saved alert clips (Retention policy managed)
├── src/
│   ├── preprocess/                # Data normalization, pose extraction, face blurring
│   ├── tracking/                  # Person tracking & bounding box management
│   ├── models/                    # MoViNet backbone, RobustPoseLSTM, Fusion Head
│   ├── ui/                        # Streamlit dashboard interface
│   ├── decision_engine.py         # Runtime Gated Late Fusion & Adaptive weighting
│   ├── interaction_engine.py      # 7D Geometric interaction feature extraction
│   ├── main_loop.py               # Real-time inference streaming loop (Appendix A.2)
│   ├── metrics_reporter.py        # System benchmark & quantitative reporter
│   └── retention_manager.py       # Suspicious clip storage & auto-cleanup policy
├── experiments/                   # Offline training scripts (train_fusion.py, train_lstm_new.py)
├── outputs/                       # Saved model checkpoints (lstm_multi_dataset.pth)
└── reports/                       # Training logs, confusion matrices, evaluation metrics

```

---

## 👥 Team Breakdown & Specific Responsibilities

### 👤 1. Phan Tiến Đạt — Core Decision & Interaction Engineer

* **Primary Modules Owned**: `src/interaction_engine.py`, `src/decision_engine.py`, `src/preprocess/tracking.py`
* **Key Technical Contributions**:
* **Temporal Tracking & Trajectory Linking**: Integrated ByteTrack / BoT-SORT trajectory tracking to keep persistent `track_id` assignments across live video windows. Implemented a fallback greedy nearest-centroid matching constraint under high occlusion or tracking failure.
* **7D Geometric Interaction Feature Engineering**: Designed and implemented mathematical/geometric feature extraction functions producing a 7-dimensional interaction vector $v_t = [v_1, v_2, \dots, v_7]^T$:
1. **Joint Velocities ($v_1$)**: Rate of positional change across 17 COCO keypoints.
2. **Body-Center Velocity ($v_2$)**: Translational velocity of human centroids.
3. **Interpersonal Distance ($v_3$)**: Minimum Euclidean distance between nearest tracked individuals.
4. **Relative Approach Velocity ($v_4$)**: Rate at which two individuals close distance.
5. **Bounding Box Overlap ($v_5$)**: Intersection-over-Union ($\text{IoU}$) of bounding boxes.
6. **Sudden Approach Direction ($v_6$)**: Directional vector indicator for abrupt closing motion.
7. **Group Density ($v_7$)**: Local spatial crowding metric surrounding active targets.


* **Non-Linear Feature Saturation Gating**: Developed saturation function $\phi(x, \text{ref}) = \frac{x}{x + \text{ref}}$ to map raw physical units into unified $[0, 1]$ bounds.
* **Runtime Adaptive Gated Late Fusion Engine**: Implemented `gated_fusion()` logic with dynamic weight adjustment based on skeletal keypoint visibility ($\text{pose\_conf}$):

$$\text{risk}_t = \text{sigmoid}(w'_{rgb} \cdot \text{score\_rgb}_t + w'_{pose} \cdot \text{score\_pose}_t + w_{interaction} \cdot \text{score\_interaction}_t + b)$$


* *Adaptive Logic*: Automatically reallocates $90\%$ of pose stream weight to the RGB stream when mean keypoint confidence drops below $\text{pose\_conf} < 0.4$ due to severe occlusion.


* **Two-Stage Temporal Smoothing & Alert Trigger**: Designed Exponential Moving Average (EMA) smoothing paired with sustained window accumulation counter $K$ to suppress false positives caused by abrupt benign movements (e.g., running or sports).



---

### 👤 2. Nguyễn Trí Anh — Offline Model Training & Baseline Specialist

* **Primary Modules Owned**: `src/models/`, `experiments/`
* **Key Contributions**:
* Trained MoViNet backbone for the RGB visual stream on RWF-2000 using PyTorch Automatic Mixed Precision (AMP).
* Built and trained `RobustPoseLSTM` temporal sequence network with dynamic `BatchNorm1d` layers for skeleton sequence classification.
* Trained linear fusion head (`train_fusion.py`) on validation splits to obtain optimal fixed decision weights:
* $w_{\text{rgb}} = 7.9172$
* $w_{\text{pose}} = 7.4938$
* $w_{\text{interaction}} = -4.5487$
* $b = -3.0940$


* Executed baseline experiments (CNN-2D+LSTM, 3D-ResNet50, I3D, SlowFast, VideoMAE) and managed public experiment tracking via [Weights & Biases](https://wandb.ai/nguyentrianh3110-fpt-university/DPL).



---

### 👤 3. Lê Thiên Khang — System Integration & Deployment Engineer

* **Primary Modules Owned**: `src/inference/`, `src/ui/`
* **Key Contributions**:
* Programmed main real-time streaming pipeline (`main_loop.py`) following Phụ phụ A.2 specification.
* Developed Streamlit Dashboard UI (`src/ui/app.py`) supporting video file uploads and live webcam streams with skeleton overlay rendering.
* Implemented automatic suspicious clip saving upon trigger activation alongside background Data Retention auto-cleanup (`retention_manager.py`).
* Performed system threshold calibration and metric reporting (`metrics_reporter.py`).



---

### 👤 4. Vũ Đức — Data Infrastructure & Preprocessing Specialist

* **Primary Modules Owned**: `src/preprocess/`, `data/metadata/`
* **Key Contributions**:
* Collected and standardized dataset samples (RWF-2000, XD-Violence, UCF-Crime) to 15 FPS and $224 \times 320$ resolution.
* Implemented RTMO/RTMPose estimator extracting 17 COCO keypoints into standardized NumPy arrays ($[T, M, 17, 3]$).
* Developed privacy-preserving automated Gaussian face blurring (`face_blur.py`).
* Built metadata generator (`metadata_generator.py`) and collected hard negative samples (sports, hugging, running).



---

## 🔄 Module Data Interface Contracts

To allow modular development and parallel simulation, all components follow standardized interfaces:

| Source Module | Output Object | Data Format / Shape | Description |
| --- | --- | --- | --- |
| **Preprocess (Đức)** | Skeleton Coordinates | NumPy Array `[T, M, 17, 3]` | $T$: Frames (15/30), $M$: Max persons (10), 17: COCO joints, 3: $[x, y, \text{conf}]$ |
| **Tracking & Interaction (Đạt)** | Feature Vector | Vector `[7]` or Array `[T, 7]` | Normalized 7D geometric interaction features |
| **Models (Anh)** | Stream Probabilities | Float `[0.0, 1.0]` | Independent danger scores for RGB and Pose streams |
| **Decision Engine (Đạt)** | Fusion Score & Alert | Float `risk_t`, Bool `alert_t` | Adaptive Gated Fusion result after EMA & counter $K$ filter |
| **UI & Retention (Khang)** | Video Output & Clip | Streamlit Buffer / `.mp4` clip | Processed live stream with skeleton overlays and alert clips |

---

## ⚙️ Configuration Parameters (`config.yaml`)

```yaml
fusion:
  w_rgb: 7.9172
  w_pose: 7.4938
  w_interaction: -4.5487
  b: -3.0940
  pose_conf_threshold: 0.4

smoothing:
  alpha: 0.3          # EMA smoothing factor
  threshold: 0.65     # Risk score activation threshold
  k_windows: 3        # Sustained high-risk windows required for alert

tracking:
  max_persons: 10
  iou_threshold: 0.3

```

---

## 📊 Performance Comparison against Baselines

| Model / Baseline | Accuracy (%) | F1-Score | FAR (%) | FPS | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| 1. CNN-2D + LSTM | 72.45 | 0.7012 | 8.42 | **45** | **22.1** |
| 2. 3D-ResNet50 | 75.12 | 0.7345 | 6.85 | 28 | 35.7 |
| 3. I3D | 78.34 | 0.7621 | 5.90 | 22 | 45.4 |
| 4. SlowFast | 80.15 | 0.7940 | 4.95 | 18 | 55.6 |
| 5. VideoMAE | 81.60 | 0.8095 | 4.40 | 12 | 83.3 |
| **Proposed Framework** | **82.83** | **0.8242** | **4.12** | **25** | **40.2** |

---

## 🚀 Quick Start & Running the Application

### 1. Installation

```bash
git clone https://github.com/your-org/school-violence-detection.git
cd school-violence-detection
pip install -r requirements.txt

```

### 2. Run Data Preprocessing

```bash
python -m src.preprocess.build_dataset

```

### 3. Run Fusion Training / Weight Tuning

```bash
python experiments/train_fusion.py

```

### 4. Launch Streamlit UI Dashboard

```bash
streamlit run src/ui/app.py

```