# Real-Time Multimodal School Violence Detection System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.61-FF4B4B.svg)](https://streamlit.io/)

An end-to-end, lightweight multimodal deep learning framework designed for real-time violence detection in school CCTV streams. The system fuses visual spatial-temporal context (**MoViNet-A0 3D-CNN**), sequential skeletal dynamics (**Pose-LSTM**), and geometric interpersonal tracking (**7D Kinematic Interaction**) via an adaptive gated decision mechanism.


https://github.com/user-attachments/assets/2dda0440-8f0c-474b-a0d2-76e3bca85405

> ⚠️ **Hardware Note:** The demo was recorded in a CPU-only environment. Real-time multi-stream inference achieves ~11.55 FPS on NVIDIA T4 GPU environments.
---

## 🏗️ System Architecture & Multimodal Pipeline

```
                          ┌───────────────────────────────┐
                          │    Input Frame Buffer (W_t)   │
                          └───────────────┬───────────────┘
                                          │ (Sliding Window: 16 frames, Stride = 3)
          ┌───────────────────────────────┼───────────────────────────────┐
          ▼                               ▼                               ▼
┌───────────────────┐           ┌───────────────────┐           ┌───────────────────┐
│    RGB Stream     │           │    Pose Stream    │           │ Interaction Stream│
│ (Causal 3D-CNN)   │           │ (YOLOv8 + LSTM)   │           │ (ByteTrack + 7D)  │
└─────────┬─────────┘           └─────────┬─────────┘           └─────────┬─────────┘
          │ s_rgb                         │ s_pose, pose_conf             │ s_inter
          └───────────────────────┬───────┴───────────────────────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │   Adaptive Gated Fusion   │ Logistic Regression Weights
                    └─────────────┬─────────────┘
                                  │ raw_risk
                                  ▼
                    ┌───────────────────────────┐
                    │  Temporal EMA (α=0.5)     │ Smoothing & Consecutive
                    │  & Counter Window (K=3)   │ Alert Accumulation
                    └─────────────┬─────────────┘
                                  │ is_alerting
                                  ▼
                    ┌───────────────────────────┐
                    │   Streamlit Dashboard &   │ Real-Time Rendering &
                    │   Clip Retention Manager  │ 7-Day Storage Policy
                    └───────────────────────────┘
```

---

## 👥 Technical Leadership & Team Breakdown

This project was developed as a team effort under a centralized technical architecture:

### 1. Phan Tiến Đạt (Team Lead & Core System Architect)
*Responsible for end-to-end system architecture, neural network engineering, core decision algorithms, mathematical modeling, multimodal optimization, and pipeline integration.*

- **System Architecture & Real-Time Pipeline**: Designed and engineered the end-to-end multi-modal streaming loop (`src/main_loop.py`), implementing dynamic frame buffering (max 45 frames, stride = 3, linspace 16-frame sampling) to synchronize 3 parallel streams.
- **Causal 3D-CNN & RGB Model Engineering**: Formulated and implemented the custom past-only padding mechanism (`CausalConv3d`) and `MoViNetA0Backbone` architecture; configured, trained, and validated the model on the RWF-2000 benchmark (`train_movinet_a0_rwf2000.ipynb`, `src/models/movinet_backbone.py`).
- **7D Kinematic Feature Engineering**: Formulated algorithms extracting 7 interpersonal dynamics metrics from skeletal keypoints: `[joint_vel, center_vel, min_dist, max_rel_vel, max_overlap, sudden_approach, group_density]` (`src/interaction_engine.py`).
- **Tracking Optimization & Scale-Adaptive Fallback**: Enhanced ByteTrack trajectory linking by developing a scale-adaptive nearest-centroid fallback mechanism (`adaptive_threshold = max(20.0, 0.8 * person_scale)`) to maintain identity consistency during close-contact collisions (`src/interaction_engine.py`).
- **Adaptive Gated Decision Engine**: Built the dynamic decision engine (`src/decision_engine.py`) with occlusion handling (reallocates 90% of Pose weight to RGB when `pose_conf < 0.4`), Exponential Moving Average (EMA, $\alpha=0.5$), and consecutive trigger accumulation ($K=3$, $\text{Threshold}=0.60$).
- **7D Kinematic Machine Learning Optimization**: Formulated feature extraction pipelines across 18,237 skeleton samples (`experiments/train_7d_classifier.py`), training a balanced Logistic Regression classifier that elevated standalone kinematic detection from 0.00% recall (heuristic baseline) to 70.45% Accuracy, 0.6703 F1-Score, and 0.7663 ROC-AUC with learned weights.
- **Multimodal Fusion Optimization**: Implemented convex optimization via Logistic Regression (`experiments/train_fusion.py`) to determine optimal global fusion coefficients ($w_{rgb}=0.0115, w_{pose}=6.1059, w_{inter}=1.0692, b=-3.2793$).
- **Automated Evaluation Suite**: Built the automated benchmark pipeline (`notebooks/end_to_end_evaluation.ipynb`) evaluating all 400 validation videos from RWF-2000 on NVIDIA T4 GPU and implemented defensive shape patches (`safe_predict`).

### 2. Nguyễn Trí Anh (Experimental Support)
- Configured experimental training metrics logging on Weights & Biases for offline fusion testing.

### 3. Lê Thiên Khang (UI & System Utilities)
- Implemented the Streamlit surveillance dashboard (`src/ui/app.py`).
- Built the quantitative metrics calculation and export reporter (`src/metrics_reporter.py`).
- Configured the automated suspicious video retention and 7-day deletion policy (`src/retention_manager.py`).

### 4. Vũ Đức (Data Infrastructure & Preprocessing Specialist)
- **Dataset Structuring**: Handled raw video collection (RWF-2000, XD-Violence, UCF-Crime) and metadata indexing (`data/metadata/metadata.csv`).
- **Data Preprocessing**: Implemented frame extraction, Gaussian face-blurring privacy filters, and pose caching utilities (`src/preprocess/`).

---

## 🔄 Module Data Interface Contracts

To enforce consistency, modular testing, and deterministic streaming across sub-modules, the system operates under the following data interface contracts:

| Module Boundary | Source File / Component | Input Data Format | Output Object & Tensor Shape | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Data Preprocessing** | `src/preprocess/` | Raw Video Stream | `metadata.csv` + NumPy `[T, M, 17, 3]` | Extracts tracking keypoints for up to $M=10$ persons across $T$ frames ($[x, y, conf]$). |
| **RGB Spatial-Temporal**| `src/models/movinet_backbone.py` | Video Window `[16, 224, 224, 3]` | Float $s_{rgb} \in [0.0, 1.0]$ | Violence probability extracted via Causal MoViNet-A0 3D-CNN. |
| **Pose Motion Sequence**| `src/models/` (Pose-LSTM) | Keypoints `[1, 16, 10, 17, 3]` | Float $s_{pose} \in [0.0, 1.0]$ | Temporal action dynamics score calculated from skeletal sequences. |
| **Kinematic Extractor** | `src/interaction_engine.py` | Keypoints `[16, 10, 17, 3]` | NumPy Vector `[7]` | Extracts 7D spatial metrics: joint vel, center vel, dist, rel vel, IoU, approach, density. |
| **7D Classifier** | `experiments/train_7d_classifier.py`| Vector `[7]` | Float $s_{inter} \in [0.0, 1.0]$ | Interaction risk probability computed via learned Logistic Regression weights. |
| **Gated Decision Engine**| `src/decision_engine.py` | $s_{rgb}, s_{pose}, s_{inter}, pose\_conf$ | Tuple `(ema_risk, is_alerting)` | Fused risk via EMA ($\alpha=0.5$) and consecutive trigger threshold ($K=3$, $\text{Thresh}=0.60$). |
| **UI & Retention Engine**| `src/ui/app.py` | Video Stream + Alert Tuple | Rendered Frame + Saved MP4 | Displays real-time risk UI and triggers automated recording with 7-day retention policy. |

---

## 📊 Benchmarks & System Performance Analysis

The system is comprehensively evaluated across three levels: **Individual Modality Backbones**, **Multimodal Decision Optimization**, and **Continuous CCTV Real-Time Simulation**.

---

### 1. Isolated Neural Stream Benchmarks

#### A. RGB Visual Stream — Causal MoViNet-A0 (RWF-2000 Benchmark)
Evaluated via `notebooks/train_movinet_a0_rwf2000.ipynb` on NVIDIA Tesla T4 GPU across 400 native validation videos:

| Architecture | Input Tensor Shape | Temporal Convolution | Best Val Accuracy | Best Val Loss |
| :--- | :--- | :--- | :--- | :--- |
| **MoViNet-A0 Backbone** | $[16, 224, 224, 3]$ | Custom Causal (Past-Only) | **74.75%** | **0.4933** |

#### B. Skeletal Motion Stream — Robust Pose-LSTM
Trained across multi-dataset skeleton sequences via `experiments/train_lstm.py` (20 Epochs, Batch Size = 64):

| Architecture | Input Vector Dimension | Loss Criterion | Best Val Accuracy | Best Val F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Robust Pose-LSTM** | $[1, 16, 10, 51]$ (Flat: 510) | Binary Cross-Entropy | **88.39%** | **0.8780** |

#### C. Standalone 7D Kinematic Optimization (18,237 Samples)
Evaluated across 18,237 skeleton sequences (`data/metadata/metadata.csv`), comparing uncalibrated heuristics against the trained Logistic Regression classifier (`experiments/train_7d_classifier.py`):

| Evaluation Metric | Heuristic Baseline (`eval_7d_standalone.py`) | Learned 7D Classifier (`train_7d_classifier.py`) | Absolute Gain |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 51.22% | **70.45%** | +19.23% |
| **Fight Precision** | 0.00% | **74.00%** | +74.00% |
| **Fight Recall** | 0.00% (Complete Miss) | **62.00%** | +62.00% |
| **F1-Score** | 0.0000 | **0.6703** | +0.6703 |
| **ROC-AUC** | 0.6372 | **0.7663** | +0.1291 |

*Learned Kinematic Parameters:*
$$\mathbf{w}_{7D} = [1.4821, -0.9941, 0.0002, 0.0845, 1.9650, -2.0497, -0.0050], \quad b = -1.2566$$

---

### 2. Offline Multimodal Late Fusion Optimization

Convex optimization via Logistic Regression (`experiments/train_fusion.py`) to derive globally optimal fusion weights across 1,000 multimodal validation samples:

| Fusion Strategy | Validation Accuracy | F1-Score | ROC-AUC | Optimal Coefficients Learned |
| :--- | :--- | :--- | :--- | :--- |
| **Adaptive Logistic Fusion** | **89.00%** | **0.8825** | **0.9572** | $w_{rgb}=0.0115, w_{pose}=6.1059, w_{inter}=1.0692, b=-3.2793$ |

---

### 3. End-to-End Real-Time CCTV Streaming Benchmark

Operational metrics evaluated on continuous streaming ingestion (`notebooks/end_to_end_evaluation.ipynb`) across all **400 RWF-2000 Validation Videos** on an **NVIDIA Tesla T4 GPU** ($K=3, \text{Threshold}=0.60, \text{Stride}=3, \alpha=0.5$):

| Metric Category | Evaluation Metric | Measured Value | Operational Role / Context |
| :--- | :--- | :--- | :--- |
| **Detection Quality** | **Pipeline Accuracy** | **68.50%** | Holistic multi-modal classification score |
| | **Precision** | **65.55%** | Confidence in triggered violence alerts |
| | **Recall (Sensitivity)** | **78.00%** | Detection coverage on actual violent incidents |
| | **F1-Score** | **71.23%** | Harmonic balance between Precision and Recall |
| | **False Alarm Rate (FAR)** | **41.00%** | Ratio of false alarms on continuous non-violent streams |
| **System Performance**| **System Throughput** | **11.55 FPS** | Real-time continuous multi-stream frame rate |
| | **End-to-End Latency** | **86.60 ms / frame**| Total ingestion-to-rendering execution time |
| | **Detection Delay** | **1.72 sec** | State accumulation window before alert activation |

---

> **Operational Insight on Detection Delay (1.72s):**  
> The 1.72-second delay represents the cold-start accumulation phase ($K=3$ consecutive positive windows with EMA smoothing). This temporal accumulation mechanism deliberately filters out transient physical spikes (such as abrupt hand waves or camera shaking) to prevent false alerts on 24/7 continuous surveillance streams.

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

### 3. Experiments & Benchmark Reproduction (Optional)
To verify benchmark metrics or retrain system weights locally:

```bash
# 1. Train 7D Kinematic Feature Classifier across 18k skeleton samples
python -m experiments.train_7d_classifier

# 2. Optimize Multimodal Late Fusion weights & auto-update config.yaml
python -m experiments.train_fusion

# 3. Train Robust Pose-LSTM motion sequence stream
python -m experiments.train_lstm

# 4. Run automated 400-clip end-to-end evaluation pipeline on GPU
jupyter notebook notebooks/end_to_end_evaluation.ipynb
```

---

### 4. Configuration (`config.yaml`)
System behaviors, fusion weights, and decision thresholds can be configured directly in `config.yaml`:

```yaml
# Learned Multimodal Fusion Parameters (Optimized via train_fusion.py)
fusion_weights:
  w_rgb: 0.0115          # Weight for Causal MoViNet-A0 3D-CNN
  w_pose: 6.1059         # Weight for Robust Pose-LSTM motion sequence
  w_interaction: 1.0692  # Weight for 7D Pairwise Kinematic Classifier
  b: -3.2793             # Calibrated Sigmoid intercept

# Real-Time Gating & Trigger Filters
thresholds:
  threshold: 0.6         # Binary violence alert threshold
  K: 3                   # Consecutive positive window trigger count
  alpha: 0.5             # Exponential Moving Average (EMA) smoothing factor

# Spatial-Temporal Normalization Baselines
ref_params:
  ref_velocity: 20.0     # Reference pixel velocity
  ref_distance: 100.0    # Reference inter-person distance
  ref_density: 5.0       # Maximum crowd density radius
```

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.