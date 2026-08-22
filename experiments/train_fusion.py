# experiments/train_fusion.py
# ==============================================================================
# MỤC ĐÍCH:
# 1. Trích xuất đồng thời 3 điểm số xác suất thực tế từ 3 nhánh:
#    - s_rgb: Điểm thị giác từ mạng 3D-CNN MoViNet-A0 (đọc video clip 16 frames)
#    - s_pose: Điểm động học từ mạng Pose-LSTM (đọc file tọa độ khớp .npy)
#    - s_inter: Điểm va chạm/hình học từ bộ trích xuất 7D Kinematics
# 2. Sử dụng Hồi quy Logistic (Logistic Regression) để tìm bộ 4 tham số tối ưu toàn cục:
#    w_rgb, w_pose, w_interaction và bias (b).
# 3. Tự động ghi đè bộ tham số tối ưu này vào file config.yaml.
# ==============================================================================

import os
import cv2
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Nạp các module cốt lõi từ thư mục src/
# InferenceService đã đóng gói sẵn cả Pose-LSTM và MoViNet để tránh lỗi import class
from src.models.inference_service import InferenceService
from src.interaction_engine import InteractionFeatureExtractor
from src.decision_engine import GatedDecisionEngine

# ==============================================================================
# BƯỚC 1: KHỞI TẠO THIẾT BỊ VÀ THIẾT LẬP ĐƯỜNG DẪN HỆ THỐNG
# ==============================================================================

# Ưu tiên sử dụng GPU (cuda) nếu có, nếu không sẽ chạy trên CPU laptop
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
METADATA_PATH = "data/metadata/metadata.csv"  # File bảng chứa đường dẫn dữ liệu
CONFIG_PATH = "config.yaml"                   # File cấu hình cần cập nhật trọng số
SAMPLE_SIZE = 1000                            # Số lượng mẫu quét để tối ưu (1000 mẫu ~ 1.5 phút trên Laptop)

print(f"--> [INIT] Khởi động tiến trình trên thiết bị: {DEVICE}")

# Khởi tạo dịch vụ suy luận tập trung: Tự động load weights cho cả Pose-LSTM và MoViNet
service = InferenceService(
    movinet_weights_path="outputs/movinet_a0_best.pth",
    pose_weights_path="outputs/lstm_multi_dataset.pth",
    device=DEVICE
)

# Khởi tạo bộ trích xuất 7 đặc trưng hình học/va chạm không gian
extractor = InteractionFeatureExtractor()

# Khởi tạo bộ động cơ ra quyết định (dùng để gọi hàm tính điểm tương tác 7D)
decision_engine = GatedDecisionEngine(config={})


# ==============================================================================
# BƯỚC 2: HÀM GIẢI MÃ VIDEO CLIP CON CHO NHÁNH RGB (MOVI-NET)
# ==============================================================================
def read_rgb_clip(clip_path):
    """
    Đọc một video clip 1.0s đã cắt sẵn, xử lý thành đúng định dạng Tensor cho MoViNet:
    - Đầu vào: Đường dẫn file video con .mp4
    - Đầu ra: Tensor PyTorch có kích thước chuẩn [1, 3, 16, 224, 224] (Batch, Channel, Time, Height, Width)
    """
    cap = cv2.VideoCapture(clip_path)
    frames = []
    
    # Đọc tối đa 16 frames (chuẩn cửa sổ thời gian 1.0s ở 15 FPS)
    while len(frames) < 16:
        ret, frame = cap.read()
        if not ret:
            break
        # MoViNet-A0 yêu cầu kích thước khung hình đúng chuẩn 224x224 pixel
        frame = cv2.resize(frame, (224, 224))
        # OpenCV mặc định là hệ màu BGR, cần chuyển sang RGB cho mạng nơ-ron
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    
    # Nếu file lỗi hoàn toàn không đọc được frame nào -> Bỏ qua
    if len(frames) == 0:
        return None
        
    # Trường hợp clip bị thiếu 1-2 frame cuối -> Lấy frame cuối cùng lặp lại cho đủ 16 frames
    while len(frames) < 16:
        frames.append(frames[-1])
        
    # Chuẩn hóa giá trị điểm ảnh từ khoảng [0, 255] về [0.0, 1.0] dạng float32
    clip_np = np.array(frames, dtype=np.float32) / 255.0
    
    # Đổi thứ tự trục từ dạng numpy [T, H, W, C] -> PyTorch Tensor [1, C, T, H, W]
    clip_tensor = torch.tensor(clip_np).permute(3, 0, 1, 2).unsqueeze(0).float()
    return clip_tensor


# ==============================================================================
# BƯỚC 3: TRÍCH XUẤT ĐIỂM SỐ XÁC SUẤT THẬT TRÊN TẬP DỮ LIỆU
# ==============================================================================
df = pd.read_csv(METADATA_PATH)

# Lấy mẫu ngẫu nhiên SAMPLE_SIZE mẫu để tối ưu nhanh trên CPU mà vẫn đảm bảo tính đại diện
if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    eval_df = df.sample(n=SAMPLE_SIZE, random_state=42)
else:
    eval_df = df

X_scores = []  # Danh sách chứa bộ 3 điểm: [[s_rgb_1, s_pose_1, s_inter_1], ...]
y_labels = []  # Danh sách chứa nhãn chuẩn: [1, 0, 1, 1, 0, ...]

# Biến đếm theo dõi chất lượng và tình trạng file trên ổ cứng
missing_pose = 0
missing_rgb = 0
corrupt_files = 0

print(f"--> [TIẾN ĐỘ] Bắt đầu quét và trích xuất điểm số trên {len(eval_df)} mẫu...")
pbar = tqdm(eval_df.iterrows(), total=len(eval_df), desc="Quét clip", unit="clip")

# Tắt tính gradient trong quá trình suy luận để tiết kiệm bộ nhớ RAM/VRAM tối đa
with torch.no_grad():
    for _, row in pbar:
        pose_path = str(row['pose_path']).strip()
        rgb_path = str(row['rgb_clip_path']).strip()
        raw_label = str(row['label']).strip().lower()
        
        # Nhãn nhị phân: 1 nếu là Fight (bạo lực), 0 nếu là NonFight (bình thường)
        label = 1 if ('fight' in raw_label and 'non' not in raw_label) else 0

        # Kiểm tra tính toàn vẹn của đường dẫn file trước khi nạp
        if not os.path.exists(pose_path):
            missing_pose += 1
            continue
        if not os.path.exists(rgb_path):
            missing_rgb += 1
            continue

        try:
            # 1. Điểm xác suất Pose-LSTM (Đọc file .npy chứa mảng 4D [16, 10, 17, 3])
            pose_data = np.load(pose_path)
            s_pose = float(service.predict_pose(pose_data))

            # 2. Điểm xác suất RGB MoViNet (Đọc clip con .mp4 16 frames)
            rgb_tensor = read_rgb_clip(rgb_path)
            if rgb_tensor is None:
                corrupt_files += 1
                continue
            s_rgb = float(service.predict_rgb(rgb_tensor.to(DEVICE)))

            # 3. Điểm xác suất 7D Kinematics (Trích xuất 7 chỉ số hình học từ pose_data)
            feats_7d = extractor.extract_features(pose_data)
            s_inter = float(decision_engine._compute_score_interaction(feats_7d))

            # Gom 3 điểm số thành 1 vector đặc trưng đầu vào X
            X_scores.append([s_rgb, s_pose, s_inter])
            y_labels.append(label)

            # Cập nhật thông tin trực tiếp lên thanh tiến trình
            pbar.set_postfix({
                "Hợp_lệ": len(y_labels),
                "Thiếu_Pose": missing_pose,
                "Thiếu_RGB": missing_rgb
            })
        except Exception:
            corrupt_files += 1
            continue

# Chuyển dữ liệu sang mảng NumPy phục vụ thuật toán tối ưu hóa
X_scores = np.array(X_scores)
y_labels = np.array(y_labels)

# In báo cáo kiểm tra dữ liệu trước khi tối ưu
print("\n" + "=" * 60)
print("              BÁO CÁO DỮ LIỆU ĐÃ TRÍCH XUẤT")
print("=" * 60)
print(f"Tổng số mẫu quét          : {len(eval_df)}")
print(f"Mẫu nạp thành công        : {len(y_labels)}")
print(f"Mẫu thiếu file Pose (.npy): {missing_pose}")
print(f"Mẫu thiếu file RGB (.mp4) : {missing_rgb}")
print(f"File hỏng / Lỗi đọc       : {corrupt_files}")
print("=" * 60)

# Chốt an toàn: Nếu số mẫu hợp lệ quá ít do đường dẫn sai thì dừng tiến trình
if len(y_labels) < 50:
    print("[LỖI] Số mẫu hợp lệ quá ít (< 50). Hãy kiểm tra lại thư mục data/!")
    exit()


# ==============================================================================
# BƯỚC 4: TỐI ƯU HÓA BỘ TRỌNG SỐ FUSION BẰNG MÁY HỌC (LOGISTIC REGRESSION)
# ==============================================================================
print("\n--> Đang giải bài toán tối ưu lồi để tìm bộ 4 tham số (w_rgb, w_pose, w_interaction, b)...")

# class_weight='balanced' giúp tự động cân bằng dữ liệu nếu số mẫu Fight/NonFight bị lệch
clf = LogisticRegression(class_weight='balanced', max_iter=500, solver='lbfgs')
clf.fit(X_scores, y_labels)

# Bóc tách trọng số w từ ma trận hệ số coef_ (kích thước [1, 3])
w_rgb = float(clf.coef_[0][0])
w_pose = float(clf.coef_[0][1])
w_interaction = float(clf.coef_[0][2])

# Bóc tách hệ số chặn bias (b) từ intercept_
b = float(clf.intercept_[0])

# Đánh giá hiệu năng của bộ trọng số vừa tìm được trên tập điểm số
y_preds = clf.predict(X_scores)
y_probs = clf.predict_proba(X_scores)[:, 1]

acc = accuracy_score(y_labels, y_preds) * 100
f1 = f1_score(y_labels, y_preds)
auc = roc_auc_score(y_labels, y_probs)

print("\n" + "=" * 60)
print("         KẾT QUẢ TỐI ƯU BỘ THAM SỐ FUSION THỰC NGHIỆM")
print("=" * 60)
print(f"Accuracy đạt được : {acc:.2f}%")
print(f"F1-Score đạt được : {f1:.4f}")
print(f"ROC-AUC đạt được  : {auc:.4f}")
print("-" * 60)
print(f"Trọng số MoViNet (w_rgb)         : {w_rgb:.4f}")
print(f"Trọng số Pose-LSTM (w_pose)      : {w_pose:.4f}")
print(f"Trọng số 7D Kinematics (w_inter) : {w_interaction:.4f}")
print(f"Hệ số chặn (bias b)              : {b:.4f}")
print("=" * 60)


# ==============================================================================
# BƯỚC 5: TỰ ĐỘNG CẬP NHẬT TRỰC TIẾP VÀO FILE CONFIG.YAML
# ==============================================================================
config_data = {}

# Đọc cấu hình hiện tại nếu file config.yaml đã tồn tại
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}

# Cập nhật mục fusion_weights với các giá trị vừa tối ưu được (làm tròn 4 chữ số thập phân)
config_data['fusion_weights'] = {
    'w_rgb': round(w_rgb, 4),
    'w_pose': round(w_pose, 4),
    'w_interaction': round(w_interaction, 4),
    'b': round(b, 4)
}

# Ghi đè file config.yaml với cấu hình mới
with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)

print(f"\n--> [THÀNH CÔNG] Đã ghi đè bộ 4 tham số tối ưu vào file: {CONFIG_PATH}")


"""
(.venv) D:\My_Project\Violence-Detection>python -m experiments.train_fusion
--> [INIT] Khởi động tiến trình trên thiết bị: cpu
[Anh - Model] Đang cấu hình mạng đề xuất MoViNet-A0 (RGB Stream)...
[InferenceService] Nạp thành công MoViNet weights từ: outputs/movinet_a0_best.pth
[InferenceService] Nạp thành công Pose-LSTM weights từ: outputs/lstm_multi_dataset.pth
--> [TIẾN ĐỘ] Bắt đầu quét và trích xuất điểm số trên 1000 mẫu...
Quét clip: 100%|█████████████████████████| 1000/1000 [01:17<00:00, 12.94clip/s, Hợp_lệ=1000, Thiếu_Pose=0, Thiếu_RGB=0]

============================================================
              BÁO CÁO DỮ LIỆU ĐÃ TRÍCH XUẤT
============================================================
Tổng số mẫu quét          : 1000
Mẫu nạp thành công        : 1000
Mẫu thiếu file Pose (.npy): 0
Mẫu thiếu file RGB (.mp4) : 0
File hỏng / Lỗi đọc       : 0
============================================================

--> Đang giải bài toán tối ưu lồi để tìm bộ 4 tham số (w_rgb, w_pose, w_interaction, b)...

============================================================
         KẾT QUẢ TỐI ƯU BỘ THAM SỐ FUSION THỰC NGHIỆM
============================================================
Accuracy đạt được : 89.00%
F1-Score đạt được : 0.8825
ROC-AUC đạt được  : 0.9572
------------------------------------------------------------
Trọng số MoViNet (w_rgb)         : 0.0115
Trọng số Pose-LSTM (w_pose)      : 6.1059
Trọng số 7D Kinematics (w_inter) : 1.0692
Hệ số chặn (bias b)              : -3.2793
============================================================

--> [THÀNH CÔNG] Đã ghi đè bộ 4 tham số tối ưu vào file: config.yaml
"""
