import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.models.movinet_backbone import MoViNetA0Backbone
from src.models.pose_lstm import RobustPoseLSTM
from src.models.x3d_backbone import X3DSBackbone


class InferenceService:
    def __init__(
        self,
        movinet_weights_path=None,
        pose_weights_path=None,
        device=None,
        rgb_arch="x3d_s",
        rgb_weights_path=None,
    ):
        """
        Unified inference service for RGB (X3D-S or legacy MoViNet-A0) and Pose-LSTM.
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rgb_arch = rgb_arch
        resolved_rgb_weights = rgb_weights_path or movinet_weights_path

        # 1. RGB Stream
        if self.rgb_arch == "x3d_s":
            self.rgb_input_size = 182
            has_local_weights = bool(resolved_rgb_weights and os.path.exists(resolved_rgb_weights))
            # If loading local fine-tuned weights, avoid downloading pretrained Kinetics weights first
            self.rgb_model = X3DSBackbone(pretrained=not has_local_weights).to(self.device)
        else:
            self.rgb_input_size = 224
            self.rgb_model = MoViNetA0Backbone().to(self.device)

        if resolved_rgb_weights and os.path.exists(resolved_rgb_weights):
            try:
                state = torch.load(resolved_rgb_weights, map_location=self.device)
                self.rgb_model.load_state_dict(state, strict=True)
                print(f"[InferenceService] Loaded {self.rgb_arch} weights from: {resolved_rgb_weights}")
            except Exception as e:
                print(f"[Warning] Failed to load RGB weights ({resolved_rgb_weights}): {e}")
        self.rgb_model.eval()

        # 2. Pose-LSTM Stream
        self.pose_model = RobustPoseLSTM().to(self.device)
        if pose_weights_path and os.path.exists(pose_weights_path):
            try:
                state_dict = torch.load(pose_weights_path, map_location=self.device)
                self.pose_model.load_state_dict(state_dict, strict=True)
                print(f"[InferenceService] Loaded Pose-LSTM weights from: {pose_weights_path}")
            except Exception as e:
                print(f"[Warning] Pose-LSTM weights mismatch ({pose_weights_path}): {e}")
        self.pose_model.eval()

        # 3. Tracker slot state
        self.id_to_slot = {}
        self.next_slot = 0

    def reset_tracks(self):
        self.id_to_slot.clear()
        self.next_slot = 0
        if hasattr(self, "pose_detector") and getattr(self.pose_detector, "predictor", None) is not None:
            self.pose_detector.predictor.trackers = []

    def extract(self, window):
        """Extract [T, 10, 17, 3] pose array on 224x224 scale + average joint confidence."""
        if isinstance(window, np.ndarray) and window.ndim >= 3 and window.shape[-2] == 17 and window.shape[-1] in [2, 3]:
            return window, 0.85

        if not hasattr(self, "pose_detector"):
            from ultralytics import YOLO
            self.pose_detector = YOLO("yolov8n-pose.pt")

        T = len(window) if window is not None else 16
        pose_buffer = np.zeros((T, 10, 17, 3), dtype=np.float32)
        valid_confs = []

        if window is not None and len(window) > 0:
            frames = list(window) if isinstance(window, (list, tuple, np.ndarray)) else []
            for t_idx, frame in enumerate(frames[:T]):
                if isinstance(frame, np.ndarray) and frame.size > 0:
                    frame_resized = cv2.resize(frame, (224, 224))
                    results = self.pose_detector.track(
                        frame_resized,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                        conf=0.25,
                        device=str(self.device),
                    )[0]

                    if results.boxes is not None and results.boxes.id is not None and results.keypoints is not None:
                        track_ids = results.boxes.id.int().cpu().numpy()
                        kpts = results.keypoints.data.cpu().numpy()

                        for idx, t_id in enumerate(track_ids):
                            if t_id not in self.id_to_slot:
                                if self.next_slot < 10:
                                    self.id_to_slot[t_id] = self.next_slot
                                    self.next_slot += 1
                                else:
                                    oldest_id = next(iter(self.id_to_slot))
                                    reused_slot = self.id_to_slot.pop(oldest_id)
                                    self.id_to_slot[t_id] = reused_slot

                            slot = self.id_to_slot[t_id]
                            pose_buffer[t_idx, slot] = kpts[idx]

                        valid_confs.append(float(np.mean(kpts[:, :, 2])))

        avg_conf = float(np.mean(valid_confs)) if valid_confs else 0.10
        return pose_buffer, avg_conf

    def predict(self, input_data) -> float:
        if isinstance(input_data, (list, np.ndarray)):
            arr = np.array(input_data) if isinstance(input_data, list) else input_data
            if arr.ndim >= 3 and arr.shape[-2] == 17 and arr.shape[-1] in [2, 3]:
                return self.predict_pose(arr)
        return self.predict_rgb(input_data)

    def _prepare_rgb_tensor(self, video_window) -> torch.Tensor | None:
        if isinstance(video_window, torch.Tensor):
            t = video_window.float()
            if t.dim() == 4:
                t = t.unsqueeze(0)
            # If uint8 / 0..255 range, scale to 0..1
            if t.max() > 1.5:
                t = t / 255.0
            if t.shape[-2] != self.rgb_input_size or t.shape[-1] != self.rgb_input_size:
                B, C, T, H, W = t.shape
                t = t.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                t = F.interpolate(t, size=(self.rgb_input_size, self.rgb_input_size), mode="bilinear", align_corners=False)
                t = t.reshape(B, T, C, self.rgb_input_size, self.rgb_input_size).permute(0, 2, 1, 3, 4)
            if self.rgb_arch == "x3d_s":
                t = (t - 0.45) / 0.225
            return t.to(self.device)

        processed_frames = []
        if isinstance(video_window, (list, tuple, np.ndarray)):
            frames = list(video_window) if isinstance(video_window, (list, tuple)) else [video_window[i] for i in range(len(video_window))]
            for f in frames:
                if isinstance(f, np.ndarray) and f.size > 0:
                    img = cv2.resize(f, (self.rgb_input_size, self.rgb_input_size))
                    if img.shape[-1] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    processed_frames.append(img.astype(np.float32) / 255.0)

        if len(processed_frames) == 0:
            return None

        while len(processed_frames) < 16:
            processed_frames.append(processed_frames[-1])
        processed_frames = processed_frames[:16]

        arr = np.array(processed_frames, dtype=np.float32)
        if self.rgb_arch == "x3d_s":
            arr = (arr - 0.45) / 0.225

        return torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)

    def predict_rgb(self, video_window_tensor) -> float:
        with torch.no_grad():
            inputs = self._prepare_rgb_tensor(video_window_tensor)
            if inputs is None:
                return 0.50
            try:
                outputs = self.rgb_model(inputs)
                return float(outputs.squeeze().item())
            except Exception as e:
                print(f"[RGB Predict Error]: {e}")
                return 0.50

    def predict_pose(self, pose_npy_array) -> float:
        if isinstance(pose_npy_array, np.ndarray):
            tensor_input = torch.from_numpy(pose_npy_array).float()
        else:
            tensor_input = pose_npy_array.float()

        if tensor_input.dim() == 4:
            tensor_input = tensor_input.unsqueeze(0)

        with torch.no_grad():
            tensor_input = tensor_input.to(self.device)
            try:
                score_tensor = self.pose_model(tensor_input)
                return float(score_tensor.squeeze().item())
            except Exception as e:
                print(f"[Pose Predict Error]: {e}")
                return 0.50
