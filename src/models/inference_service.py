import torch
import numpy as np
from src.models.pose_lstm import RobustPoseLSTM
from src.models.movinet_backbone import MoViNetA0Backbone  # <--- Import model MoViNet thật

class InferenceService:
    def __init__(self, movinet_weights_path=None, pose_weights_path=None, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. Đóng gói nhánh RGB MoViNet
        self.rgb_model = MoViNetA0Backbone().to(self.device)
        if movinet_weights_path:
            try:
                self.rgb_model.load_state_dict(torch.load(movinet_weights_path, map_location=self.device))
            except Exception as e:
                print(f"[Warning] Không thể load weights MoViNet, dùng model mặc định: {e}")
        self.rgb_model.eval()
            
        # 2. Đóng gói nhánh Pose LSTM
        self.pose_model = RobustPoseLSTM().to(self.device)
        if pose_weights_path:
            try:
                state_dict = torch.load(pose_weights_path, map_location=self.device)
                self.pose_model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"[Warning] Không thể load weights Pose LSTM: {e}")
        self.pose_model.eval()

    def predict_rgb(self, video_window_tensor) -> float:
        with torch.no_grad():
            # Chuyển đổi định dạng tensor đầu vào
            if isinstance(video_window_tensor, np.ndarray):
                video_window_tensor = torch.from_numpy(video_window_tensor).float()
            
            if video_window_tensor.dim() == 4: # [T, C, H, W] -> [1, T, C, H, W]
                video_window_tensor = video_window_tensor.unsqueeze(0)
                
            inputs = video_window_tensor.to(self.device)
            outputs = self.rgb_model(inputs)
            return float(outputs.squeeze().item())

    def predict_pose(self, pose_npy_array) -> float:
        if isinstance(pose_npy_array, np.ndarray):
            tensor_input = torch.from_numpy(pose_npy_array).float()
        else:
            tensor_input = pose_npy_array
            
        if tensor_input.dim() == 4: # [T, M, Joints, Coord] -> [1, T, M, Joints, Coord]
            tensor_input = tensor_input.unsqueeze(0)
            
        with torch.no_grad():
            tensor_input = tensor_input.to(self.device)
            score_tensor = self.pose_model(tensor_input)
            return float(score_tensor.squeeze().item())