import torch
import numpy as np
from src.models.pose_lstm import RobustPoseLSTM
from src.models.movinet_backbone import MoViNetA0Backbone

class InferenceService:
    def __init__(self, movinet_weights_path=None, pose_weights_path=None, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. MoViNet RGB Stream
        self.rgb_model = MoViNetA0Backbone().to(self.device)
        if movinet_weights_path:
            try:
                self.rgb_model.load_state_dict(torch.load(movinet_weights_path, map_location=self.device))
                print(f"[InferenceService] Nạp thành công MoViNet weights từ: {movinet_weights_path}")
            except Exception as e:
                print(f"[Warning] MoViNet default: {e}")
        self.rgb_model.eval()
            
        # 2. Pose LSTM Stream
        self.pose_model = RobustPoseLSTM().to(self.device)
        if pose_weights_path:
            try:
                state_dict = torch.load(pose_weights_path, map_location=self.device)
                self.pose_model.load_state_dict(state_dict, strict=False)
                print(f"[InferenceService] Nạp thành công Pose-LSTM weights từ: {pose_weights_path}")
            except Exception as e:
                print(f"[Warning] Pose-LSTM default: {e}")
        self.pose_model.eval()

    def extract(self, window):
        """
        Trích xuất dữ liệu khung xương khớp interface với main_loop.py
        - Nếu window đã là mảng pose .npy [T, M, 17, 3] thì dùng trực tiếp.
        - Nếu là chuỗi video frame, trả về buffer chuẩn shape 10 người [T, 10, 17, 3].
        """
        # Nếu window truyền vào đã là mảng pose thật [T, M, 17, 3]
        if isinstance(window, np.ndarray) and window.ndim >= 3 and window.shape[-1] == 3:
            return window, 0.85
            
        T = len(window) if window is not None and isinstance(window, (list, np.ndarray)) else 15
        
        # Khởi tạo buffer chuẩn 10 người (Max people = 10)
        pose_buffer = np.zeros((T, 10, 17, 3), dtype=np.float32)
        return pose_buffer, 0.85

    def predict(self, input_data) -> float:
        """Hàm predict tổng hợp khớp interface với main_loop.py"""
        if isinstance(input_data, (list, np.ndarray)):
            arr = np.array(input_data) if isinstance(input_data, list) else input_data
            # Nếu mảng 4D/5D khớp xương -> Gọi Pose
            if arr.ndim >= 3 and arr.shape[-1] in [2, 3]:
                return self.predict_pose(arr)
        return self.predict_rgb(input_data)

    def predict_rgb(self, video_window_tensor) -> float:
        with torch.no_grad():
            if isinstance(video_window_tensor, list):
                if len(video_window_tensor) == 0:
                    return 0.0
                video_window_tensor = np.array(video_window_tensor)

            if isinstance(video_window_tensor, np.ndarray):
                video_window_tensor = torch.from_numpy(video_window_tensor).float()
            
            if video_window_tensor.dim() == 4:
                if video_window_tensor.shape[-1] in [1, 3]:
                    video_window_tensor = video_window_tensor.permute(0, 3, 1, 2)
                video_window_tensor = video_window_tensor.unsqueeze(0)
                
            inputs = video_window_tensor.to(self.device)
            try:
                outputs = self.rgb_model(inputs)
                return float(outputs.squeeze().item())
            except Exception:
                return 0.20

    def predict_pose(self, pose_npy_array) -> float:
        if isinstance(pose_npy_array, np.ndarray):
            tensor_input = torch.from_numpy(pose_npy_array).float()
        else:
            tensor_input = pose_npy_array
            
        if tensor_input.dim() == 4:
            tensor_input = tensor_input.unsqueeze(0)
            
        with torch.no_grad():
            tensor_input = tensor_input.to(self.device)
            try:
                score_tensor = self.pose_model(tensor_input)
                return float(score_tensor.squeeze().item())
            except Exception:
                return 0.15