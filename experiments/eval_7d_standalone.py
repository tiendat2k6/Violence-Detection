# chạy đánh giá độc lập nhánh 7D Kinematics

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score, precision_score

from src.interaction_engine import InteractionFeatureExtractor
from src.decision_engine import GatedDecisionEngine

METADATA_PATH = "data/metadata/metadata.csv"

# 1. Đọc metadata trực tiếp theo đúng cấu trúc cột
df = pd.read_csv(METADATA_PATH)

extractor = InteractionFeatureExtractor()
decision_engine = GatedDecisionEngine(config={})

y_true = []
y_scores = []

print(f"--> Bắt đầu quét độc lập nhánh 7D Kinematics trên {len(df)} mẫu dữ liệu...")

for _, row in tqdm(df.iterrows(), total=len(df), desc="Đang trích xuất & chấm điểm 7D"):
    pose_path = str(row['pose_path']).strip()
    raw_label = str(row['label']).strip().lower()
    
    # 1 cho Fight, 0 cho NonFight
    label = 1 if ('fight' in raw_label and 'non' not in raw_label) else 0

    if not os.path.exists(pose_path):
        continue

    try:
        pose_data = np.load(pose_path) # [16, 10, 17, 3]
        feats_7d = extractor.extract_features(pose_data)
        score_7d = decision_engine._compute_score_interaction(feats_7d)

        y_scores.append(score_7d)
        y_true.append(label)
    except Exception:
        continue

y_scores = np.array(y_scores)
y_true = np.array(y_true)

if len(y_true) == 0:
    print("\n[LỖI] Không tìm thấy file .npy nào từ đường dẫn pose_path trong metadata.csv!")
else:
    y_pred = (y_scores >= 0.5).astype(int)

    print("\n" + "=" * 50)
    print("===== KẾT QUẢ ĐỘC LẬP NHÁNH 7D KINEMATICS =====")
    print("=" * 50)
    print(f"Tổng số mẫu kiểm thử : {len(y_true)}")
    print(f"Accuracy (Độ chính xác) : {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"Precision (Độ chuẩn xác): {precision_score(y_true, y_pred, zero_division=0) * 100:.2f}%")
    print(f"Recall (Độ nhạy bắt vụ) : {recall_score(y_true, y_pred, zero_division=0) * 100:.2f}%")
    print(f"F1-Score                : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    if len(np.unique(y_true)) > 1:
        print(f"ROC-AUC                 : {roc_auc_score(y_true, y_scores):.4f}")
    print("=" * 50)
    
    
"""
(.venv) D:\My_Project\Violence-Detection>python -m experiments.eval_7d_standalone
--> Bắt đầu quét độc lập nhánh 7D Kinematics trên 18237 mẫu dữ liệu...
Đang trích xuất & chấm điểm 7D: 100%|████████████████████████████████████████████| 18237/18237 [08:28<00:00, 35.88it/s]

==================================================
===== KẾT QUẢ ĐỘC LẬP NHÁNH 7D KINEMATICS =====
==================================================
Tổng số mẫu kiểm thử : 18237
Accuracy (Độ chính xác) : 51.22%
Precision (Độ chuẩn xác): 0.00%
Recall (Độ nhạy bắt vụ) : 0.00%
F1-Score                : 0.0000
ROC-AUC                 : 0.6372
==================================================
"""
