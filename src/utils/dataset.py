# Bộ nạp và chuẩn hóa dữ liệu đa phương thức
# File này đọc bảng metadata CSV tổng hợp để gom và xử lý đồng thời 4 dòng dữ liệu độc lập (
# Nhãn nhị phân, Tensor khung xương, Vector hình học 7D, và Đường dẫn video RGB) 
# phục vụ cho việc huấn luyện mô hình Pose-LSTM hoặc Fusion Head

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
import cv2

class MultiDatasetManager(Dataset):
    def __init__(self, metadata_path, split='train', num_frames=16, transform=None):
        """
        Đọc metadata đã chuẩn hóa, bắt buộc lọc đúng split (train/val/test) để chống data leakage.
        """
        self.df = pd.read_csv(metadata_path)
        if split is not None:
            if 'split' not in self.df.columns:
                raise ValueError(
                    f"Metadata '{metadata_path}' missing 'split' column. "
                    "Refusing to train/eval without explicit video-level train/val split."
                )
            self.df = self.df[self.df['split'] == split].reset_index(drop=True)
            if len(self.df) == 0:
                raise ValueError(f"No samples found for split='{split}' in '{metadata_path}'.")

        self.num_frames = num_frames
        self.transform = transform
        
        # Danh sách các nhãn gốc được coi là bạo lực (Violence) trong UCF và XD
        self.violence_keywords = [
            'fight', 'fighting', 'abuse', 'assault', 'riot', 'shoot', 
            'shooting', 'robbery', 'explosion', 'accident', 'arson'
        ]

    def __len__(self):
        return len(self.df)

    def _parse_binary_label(self, raw_label):
        """
        Quy đổi đa nhãn từ 3 dataset về nhị phân (0: An toàn, 1: Bạo lực)
        """
        if pd.isna(raw_label):
            return 0
        lbl_clean = str(raw_label).strip().lower()
        
        # Xử lý tập RWF-2000 chuẩn gốc
        if lbl_clean in ['fight', 'violence', '1', '1.0']:
            return 1
        if lbl_clean in ['nonfight', 'normal', '0', '0.0']:
            return 0
            
        # Bộ lọc từ khóa cho UCF-Crime và XD-Violence
        for keyword in self.violence_keywords:
            if keyword in lbl_clean:
                return 1
        return 0

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Đọc và chuẩn hóa nhãn nhị phân
        binary_label = self._parse_binary_label(row.get('label', 0))
        
        # 2. Xử lý luồng Pose xương [T, 10, 17, 3] từ Đức
        pose_path = row.get('pose_path', '')
        if pd.isna(pose_path) or not Path(pose_path).exists():
            # Tạo mảng trống dự phòng nếu file lỗi/thiếu
            pose_features = np.zeros((self.num_frames, 10, 17, 3), dtype=np.float32)
        else:
            try:
                pose_features = np.load(str(pose_path)).astype(np.float32)
                # Đảm bảo cắt/đệm chuẩn số frame cam kết
                if pose_features.shape[0] > self.num_frames:
                    pose_features = pose_features[:self.num_frames]
                elif pose_features.shape[0] < self.num_frames:
                    pad_width = self.num_frames - pose_features.shape[0]
                    pose_features = np.pad(pose_features, ((0, pad_width), (0,0), (0,0), (0,0)), mode='constant')
            except:
                pose_features = np.zeros((self.num_frames, 10, 17, 3), dtype=np.float32)

        # 3. Luồng nạp 7 chỉ số hình học từ ĐẠT
        # Đạt cam kết trả ra ma trận hoặc vector trung bình cho cả cửa sổ
        interaction_list = [
            row.get('joint_velocities', 0.0),
            row.get('body_center_velocity', 0.0),
            row.get('distance', 0.0),
            row.get('relative_velocity', 0.0),
            row.get('overlap_box', 0.0),
            row.get('sudden_approach', 0.0),
            row.get('group_density', 0.0)
        ]
        interaction_feat = np.array(interaction_list, dtype=np.float32)
        # Thay thế giá trị NaN bất ngờ bằng 0.0 để tránh gãy đồ thị tính toán
        interaction_feat = np.nan_to_num(interaction_feat)

        # 4. Luồng xử lý RGB (Để MoViNet đọc)
        rgb_path = row.get('rgb_clip_path', '')
        # Lưu ý: Nhánh RGB lớn sẽ được giải mã trực tiếp trong file train bằng OpenCV 
        # để tối ưu bộ nhớ RAM, ở đây ta chỉ trả về đường dẫn chuỗi hình ảnh.

        return {
            "pose": torch.from_numpy(pose_features),
            "interaction": torch.from_numpy(interaction_feat),
            "rgb_path": str(rgb_path),
            "label": torch.tensor(binary_label, dtype=torch.float32)
        }