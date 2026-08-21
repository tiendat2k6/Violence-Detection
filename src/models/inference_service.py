# tầng điều phối của toàn hệ thống để chạy frontend 

import torch
import numpy as np
import cv2
from src.models.pose_lstm import RobustPoseLSTM
from src.models.movinet_backbone import MoViNetA0Backbone

class InferenceService:
    def __init__(self, movinet_weights_path=None, pose_weights_path=None, device=None):
        """
        Khởi tạo Service Inference hợp nhất 2 nhánh mô hình:
        1. MoViNet-A0 (RGB Stream): Phân tích video không gian - thời gian.
        2. RobustPoseLSTM (Pose Stream): Phân tích chuỗi khớp xương.
        """
        # Tự động nhận diện thiết bị tính toán (GPU CUDA nếu có, ngược lại dùng CPU)
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # =========================================================================
        # 1. KHỞI TẠO MẠNG RGB MOVINET-A0
        # =========================================================================
        self.rgb_model = MoViNetA0Backbone().to(self.device)
        if movinet_weights_path:
            try:
                # Nạp weights đã train trên tập RWF-2000 xuống GPU/CPU
                self.rgb_model.load_state_dict(torch.load(movinet_weights_path, map_location=self.device))
                print(f"[InferenceService] Nạp thành công MoViNet weights từ: {movinet_weights_path}")
            except Exception as e:
                print(f"[Warning] MoViNet default: {e}")
        # Chuyển mô hình sang chế độ Eval (Tắt Dropout, cố định BatchNorm)
        self.rgb_model.eval()
            
        # =========================================================================
        # 2. KHỞI TẠO MẠNG POSE-LSTM
        # =========================================================================
        self.pose_model = RobustPoseLSTM().to(self.device)
        if pose_weights_path:
            try:
                state_dict = torch.load(pose_weights_path, map_location=self.device)
                # strict=False giúp linh hoạt nếu kích thước layer có chút chênh lệch nhỏ
                self.pose_model.load_state_dict(state_dict, strict=False)
                print(f"[InferenceService] Nạp thành công Pose-LSTM weights từ: {pose_weights_path}")
            except Exception as e:
                print(f"[Warning] Pose-LSTM default: {e}")
        self.pose_model.eval()
        
        # =========================================================================
        # 3. KHỞI TẠO BYTE TRACKER (7D Interaction Feature Extractor)
        # =========================================================================
        self.id_to_slot = {}
        self.next_slot = 0

    def extract(self, window):
        """Soi khớp chuẩn hóa scale 224x224 khớp với PoseLSTM & InteractionEngine"""
        if isinstance(window, np.ndarray) and window.ndim >= 3 and window.shape[-2] == 17 and window.shape[-1] in [2, 3]:
            return window, 0.85

        if not hasattr(self, 'pose_detector'):
            from ultralytics import YOLO
            self.pose_detector = YOLO('yolov8n-pose.pt')

        T = len(window) if window is not None else 16
        pose_buffer = np.zeros((T, 10, 17, 3), dtype=np.float32)
        valid_confs = []

        if window is not None and len(window) > 0:
            frames = list(window) if isinstance(window, (list, tuple, np.ndarray)) else []

            for t_idx, frame in enumerate(frames[:T]):
                if isinstance(frame, np.ndarray) and frame.size > 0:
                    h, w = frame.shape[:2]
                    # Resize về 224x224 trước khi soi khớp để đồng bộ Scale với PoseLSTM
                    frame_resized = cv2.resize(frame, (224, 224))
                    
                    results = self.pose_detector.track(
                        frame_resized, 
                        persist=True, 
                        tracker="bytetrack.yaml", 
                        verbose=False, 
                        conf=0.25,
                        device=str(self.device)
                    )[0]

                    if results.boxes is not None and results.boxes.id is not None and results.keypoints is not None:
                        track_ids = results.boxes.id.int().cpu().numpy()
                        kpts = results.keypoints.data.cpu().numpy() # Tọa độ chuẩn trên khung 224x224

                        for idx, t_id in enumerate(track_ids):
                            if t_id not in self.id_to_slot:
                                if self.next_slot < 10:
                                    self.id_to_slot[t_id] = self.next_slot
                                    self.next_slot += 1
                                else:
                                    # Xoá ID cũ nhất để nhường chỗ cho người mới
                                    oldest_id = next(iter(self.id_to_slot))
                                    reused_slot = self.id_to_slot.pop(oldest_id)
                                    self.id_to_slot[t_id] = reused_slot
                            
                            slot = self.id_to_slot[t_id]
                            pose_buffer[t_idx, slot] = kpts[idx]

                        valid_confs.append(np.mean(kpts[:, :, 2]))

        avg_conf = float(np.mean(valid_confs)) if valid_confs else 0.10
        return pose_buffer, avg_conf

    def predict(self, input_data) -> float:
        """
        Hàm điều hướng dự đoán tổng hợp (Bridge Interface cho main_loop.py):
        - Nếu dữ liệu là Mảng Khớp Xương (17 joints) -> Chuyển sang nhánh Pose-LSTM.
        - Ngược lại (Dữ liệu Frame Video) -> Chuyển sang nhánh MoViNet RGB.
        """
        if isinstance(input_data, (list, np.ndarray)):
            arr = np.array(input_data) if isinstance(input_data, list) else input_data
            # Kiểm tra chính xác số lượng khớp xương ở chiều áp cuối shape[-2] == 17
            if arr.ndim >= 3 and arr.shape[-2] == 17 and arr.shape[-1] in [2, 3]:
                return self.predict_pose(arr)
                
        return self.predict_rgb(input_data)

    def predict_rgb(self, video_window_tensor) -> float:
        """
        Dự đoán điểm rủi ro bạo lực từ nhánh không gian - thời gian RGB (MoViNet-A0).
        Thực hiện Resizing (224x224), Normalization (/255.0) và Permute Tensor chuẩn PyTorch Conv3D.
        """
        with torch.no_grad():
            processed_frames = []
            
            # 🟢 [SỬA LỖI 4]: ĐỒNG BỘ CHUẨN HÓA CHO CẢ LIST LẪN NUMPY ARRAY
            if isinstance(video_window_tensor, (list, np.ndarray)):
                frames = list(video_window_tensor) if isinstance(video_window_tensor, list) else [video_window_tensor[i] for i in range(len(video_window_tensor))]
                
                for f in frames:
                    if isinstance(f, np.ndarray) and f.size > 0:
                        # 1. Resize khung hình về chuẩn 224x224 cho MoViNet
                        img = cv2.resize(f, (224, 224))
                        # 2. Đảm bảo hệ màu chuyển đúng BGR -> RGB
                        if img.shape[-1] == 3:
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        # 3. Chuẩn hóa dải pixel từ [0..255] về [0.0..1.0] float32
                        processed_frames.append(img.astype(np.float32) / 255.0)

            # Fallback an toàn nếu không đọc được frame nào
            if len(processed_frames) == 0:
                return 0.20

            # Bù đệm (Padding) bằng frame cuối hoặc cắt bớt cho đúng 16 frames chuẩn MoViNet
            while len(processed_frames) < 16:
                processed_frames.append(processed_frames[-1])
            processed_frames = processed_frames[:16]

            # Ép về mảng NumPy: Shape [16, 224, 224, 3]
            arr = np.array(processed_frames, dtype=np.float32)
            
            # Hoán đổi trục chuẩn định dạng Conv3D PyTorch:
            # Từ [Time=16, Height=224, Width=224, Channels=3]
            # Sang [Batch=1, Channels=3, Time=16, Height=224, Width=224]
            tensor_input = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)

            # Đẩy Tensor lên thiết bị GPU/CPU
            inputs = tensor_input.to(self.device)
            try:
                outputs = self.rgb_model(inputs)
                # Trả về kết quả xác suất đơn [0.0 -> 1.0]
                return float(outputs.squeeze().item())
            except Exception as e:
                print(f"[MoViNet Predict Error]: {e}")
                return 0.20

    def predict_pose(self, pose_npy_array) -> float:
        """
        Dự đoán điểm rủi ro bạo lực từ nhánh chuỗi khung xương (Pose-LSTM).
        Nạp mảng [Batch=1, T=16, Max_People=10, Joints=17, Coord=3] vào mạng LSTM.
        """
        if isinstance(pose_npy_array, np.ndarray):
            tensor_input = torch.from_numpy(pose_npy_array).float()
        else:
            tensor_input = pose_npy_array
            
        # Nếu thiếu chiều Batch Size (4D) -> Bổ sung chiều Batch thành 5D bằng unsqueeze(0)
        if tensor_input.dim() == 4:
            tensor_input = tensor_input.unsqueeze(0)
            
        with torch.no_grad():
            tensor_input = tensor_input.to(self.device)
            try:
                score_tensor = self.pose_model(tensor_input)
                return float(score_tensor.squeeze().item())
            except Exception:
                return 0.15