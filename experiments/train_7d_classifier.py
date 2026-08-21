# experiments/train_7d_classifier.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score

from src.interaction_engine import InteractionFeatureExtractor

METADATA_PATH = "data/metadata/metadata.csv"
df = pd.read_csv(METADATA_PATH)

extractor = InteractionFeatureExtractor()

X = []
y = []

print("--> Đang trích xuất ma trận đặc trưng 7D từ 18k file .npy...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    pose_path = str(row['pose_path']).strip()
    raw_label = str(row['label']).strip().lower()
    label = 1 if ('fight' in raw_label and 'non' not in raw_label) else 0

    if not os.path.exists(pose_path):
        continue

    try:
        pose_data = np.load(pose_path)
        feats_7d = extractor.extract_features(pose_data)
        X.append(feats_7d)
        y.append(label)
    except Exception:
        continue

X = np.array(X)
y = np.array(y)

# Chia Train / Test (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Huấn luyện mô hình Logistic Regression (Chạy mất 0.5s trên CPU)
clf = LogisticRegression(class_weight='balanced', max_iter=1000)
clf.fit(X_train, y_train)

# Đánh giá trên tập Test
y_probs = clf.predict_proba(X_test)[:, 1]
y_preds = clf.predict(X_test)

print("\n" + "=" * 50)
print("===== KẾT QUẢ NHÁNH 7D VỚI TRỌNG SỐ TỐI ƯU =====")
print("=" * 50)
print(f"Accuracy : {accuracy_score(y_test, y_preds) * 100:.2f}%")
print(f"F1-Score : {f1_score(y_test, y_preds):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_probs):.4f}")
print("\nBáo cáo chi tiết:")
print(classification_report(y_test, y_preds, target_names=['NonFight', 'Fight']))

print("\nTrọng số học được của 7 đặc trưng [joint_vel, center_vel, min_dist, rel_vel, overlap, sudden, density]:")
print(np.round(clf.coef_[0], 4))
print(f"Bias (hệ số chặn): {clf.intercept_[0]:.4f}")

"""
(.venv) D:\My_Project\Violence-Detection>python -m experiments.train_7d_classifier
--> Đang trích xuất ma trận đặc trưng 7D từ 18k file .npy...
100%|████████████████████████████████████████████████████████████████████████████| 18237/18237 [07:31<00:00, 40.35it/s]

==================================================
===== KẾT QUẢ NHÁNH 7D VỚI TRỌNG SỐ TỐI ƯU =====
==================================================
Accuracy : 70.45%
F1-Score : 0.6703
ROC-AUC  : 0.7663

Báo cáo chi tiết:
              precision    recall  f1-score   support

    NonFight       0.68      0.79      0.73      1869
       Fight       0.74      0.62      0.67      1779

    accuracy                           0.70      3648
   macro avg       0.71      0.70      0.70      3648
weighted avg       0.71      0.70      0.70      3648


Trọng số học được của 7 đặc trưng [joint_vel, center_vel, min_dist, rel_vel, overlap, sudden, density]:
[     1.4821     -0.9941      0.0002      0.0845       1.965     -2.0497      -0.005]
Bias (hệ số chặn): -1.2566
"""
