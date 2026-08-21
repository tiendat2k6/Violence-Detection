# Real-Time Multimodal School Violence Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.61-FF4B4B.svg)](https://streamlit.io/)

An end-to-end, lightweight multimodal deep learning framework designed for real-time violence detection in school CCTV streams. The system fuses visual spatial-temporal context (**MoViNet-A0 3D-CNN**), sequential skeletal dynamics (**Pose-LSTM**), and geometric interpersonal tracking (**7D Kinematic Interaction**) via an adaptive gated decision mechanism.


https://github.com/user-attachments/assets/2dda0440-8f0c-474b-a0d2-76e3bca85405

> ⚠️ **Hardware Note:** The demo was recorded in a CPU-only environment. Real-time performance (25–30+ FPS) requires an NVIDIA GPU or dedicated edge accelerator.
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
│ (MoViNet-A0 3DCNN)│           │  (YOLOv8 + LSTM)  │           │ (ByteTrack + 7D)  │
└─────────┬─────────┘           └─────────┬─────────┘           └─────────┬─────────┘
          │ score_rgb                     │ score_pose, pose_conf         │ score_inter
          └───────────────────────┬───────┴───────────────────────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │   Adaptive Gated Fusion   │ Dynamic Weight Allocation
                    └─────────────┬─────────────┘
                                  │ risk_t
                                  ▼
                    ┌───────────────────────────┐
                    │  Temporal EMA & Counter K │ False Positive Suppression
                    └─────────────┬─────────────┘
                                  │ alert_t
                                  ▼
                    ┌───────────────────────────┐
                    │   Streamlit Dashboard &   │ Real-time Rendering
                    │   Clip Retention Manager  │ & Auto-Saving
                    └───────────────────────────┘
```

---

## 👥 Technical Leadership & Team Breakdown

This project was developed as a team effort under a centralized technical architecture:

### 1. Phan Tiến Đạt (Team Lead & Core System Architect)
*Responsible for end-to-end system architecture, model training, core decision algorithms, mathematical modeling, and pipeline integration.*

- **System Architecture & Core Pipeline**: Designed and engineered the end-to-end multi-modal streaming pipeline (`main_loop.py`), unifying independent model streams into a cohesive real-time execution loop.
- **RGB Model Training (MoViNet-A0)**: Configured, trained, and evaluated the MoViNet-A0 3D-CNN backbone on Google Colab GPU environments using PyTorch (`train_movinet_a0_rwf2000.ipynb`).
- **7D Kinematic Feature Engineering**: Formulated algorithms to extract spatial interaction metrics from skeletal keypoints (Joint Velocities, Center Translation, Proximity, Relative Approach Speeds, Bounding-Box IoU, Group Density).
- **Tracking Optimization & Centroid Fallback**: Enhanced ByteTrack trajectory linking in `interaction_engine.py` by engineering a Greedy Nearest-Centroid Fallback mechanism with distance constraints (`max_match_distance`) to prevent ID switching during high-speed collisions.
- **Mathematical Modeling & Normalization**: Formulated non-linear saturation functions $\phi(x, \text{ref}) = \frac{x}{x + \text{ref}}$ to map raw physical units (pixels, speeds) into bounded $[0, 1]$ risk probabilities.
- **Adaptive Gated Fusion & Decision Engine**: Built the dynamic fusion engine (`decision_engine.py`) that reallocates $90\%$ of Pose stream weights to RGB during tracking occlusions (`pose_conf < 0.4`).
- **Signal Processing & False Alarm Filter**: Developed the two-stage temporal filter (EMA + $K$-window state accumulator) to suppress transient false alarms on continuous CCTV streams.
- **Automated Evaluation & Defensive Patching**: Developed the automated evaluation suite for 400 validation clips (`end_to_end_evaluation.ipynb`) and implemented defensive `safe_predict` patches to handle dynamic input Tensor shapes seamlessly.

### 2. Nguyễn Trí Anh (Experimental Support)
- Configured experimental training metrics logging on Weights & Biases for offline fusion head testing.

### 3. Lê Thiên Khang (UI & Documentation Specialist)
- Assisted in building the initial Streamlit dashboard layout for video rendering.
- Contributed to drafting literature reviews and project documentation.

### 4. Vũ Đức (Data Preprocessing Assistant)
- Assisted in raw dataset gathering (RWF-2000) and frame extraction scripts.
- Implemented basic Gaussian face blurring utilities for privacy protection.

---

## 🔄 Module Data Interface Contracts

To enforce consistency across sub-modules, the system strictly operates under the following data interface specifications:

| Module Boundary | Output Data Object | Format / Tensor Shape | Description |
| :--- | :--- | :--- | :--- |
| **Pose Pipeline** | Skeleton Coordinates | NumPy `[T, M, 17, 3]` | `T`: Frames, `M`: Max persons, `17`: COCO joints, `3`: $[x, y, conf]$ |
| **Interaction Engine** | Kinematic Features | NumPy Array `[7]` | Normalized 7D geometric interaction features |
| **Deep Neural Streams** | Risk Probabilities | Float `[0.0, 1.0]` | Independent violence risk scores for RGB and Pose streams |
| **Decision Engine** | Fusion Score & Alert | Float `risk_t`, Bool `alert_t` | Fused score after EMA smoothing and `K`-window thresholding |

---

## 📊 Benchmarks & System Performance Analysis

The framework is evaluated across two distinct criteria: **Model Backbone Capability** (Offline Benchmark) and **Real-Time Streaming Pipeline Behavior** (Continuous CCTV Simulation).

### 1. Offline RGB Backbone Benchmark (RWF-2000 Validation Set - 400 Clips)
Evaluating standalone MoViNet-A0 spatial-temporal visual backbone via `notebooks/train_movinet_a0_rwf2000.ipynb` on NVIDIA T4 GPU:

| Model / Stream Configuration | Best Val Accuracy | Best Val Loss |
| :--- | :--- | :--- |
| **MoViNet-A0 (RGB Spatial-Temporal)** | **74.75%** | **0.4933** |

### 2. End-to-End Real-Time Deployment Statistics (NVIDIA T4 GPU)
Operational statistics under continuous video stream ingestion (`main_loop.py`), exported via `notebooks/evaluation_rwf-2000-val.txt`:

| System Metric | Measured Value | Operational Note |
| :--- | :--- | :--- |
| **Pipeline Accuracy** | **56.25%** | End-to-end full system score (Precision: 58.74%, Recall: 42.00%) |
| **System Throughput** | **10.76 FPS** | Real-time multi-modal stream processing speed |
| **End-to-End Latency** | **92.95 ms / frame** | Frame ingestion to decision rendering delay |
| **Detection Delay** | **1.76 sec** | Cold-start accumulation window ($K=5$ consecutive filter) |

> **Architectural Trade-off Analysis (Cold-Start vs. False Alarm Suppression):** 
> On short, independent 5-second evaluation clips, the $K$-consecutive window accumulator ($K=5$) and EMA temporal smoothing introduce a ~1.76s Cold-Start delay before firing an alert. This is an intentional engineering trade-off: accepting minor activation latency on short trimmed clips in exchange for drastically suppressing False Positive alarms on continuous 24/7 surveillance feeds.

---

## 🚀 Quick Start

### 1. Installation
```bash
# 1. Clone repository
git clone https://github.com/tiendat2k6/Violence-Detection.git
cd Violence-Detection

# 2. Install dependencies
pip install -r requirements.txt

```

### 2. Running the System
To launch the real-time Streamlit surveillance dashboard:
```bash
streamlit run src/ui/app.py
```

### 3. Configuration (`config.yaml`)
System behaviors can be hot-swapped without recompiling:
```yaml
fusion_weights:
  w_rgb: 1.0          # Normalized RGB weight
  w_pose: 1.0         # Normalized Pose weight
  w_interaction: 1.0  # Normalized Interaction weight
  b: -1.5             # Calibrated Sigmoid Bias for balanced risk scoring

thresholds:
  threshold: 0.50     # Standard binary decision threshold

ref_params:
  ref_velocity: 20.0  
  ref_distance: 100.0 
  ref_density: 5.0    
```
