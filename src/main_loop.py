# Nhạc trưởng điều phối của toàn bộ hệ thống.
# File này không trực tiếp định nghĩa mô hình AI mà chịu trách nhiệm 
# kết nối 5 module độc lập lại với nhau, quản lý bộ đệm khung hình trượt (Sliding Window), 
# điều tiết nhịp độ tính toán để tối ưu FPS 
# và xuất dữ liệu liên tục cho giao diện Streamlit hiển thị.

import collections
import numpy as np
import time

class RealTimeInferenceLoop:
    def __init__(self, config, pose_module, rgb_model, tracking_module, decision_engine, retention_mgr):
        """
        Khởi tạo Vòng lặp Suy luận Trực tiếp (Real-Time Inference Loop).
        Nhiệm vụ: Kết nối và điều phối đồng bộ toàn bộ 5 modules.
        """
        self.threshold = config.get('threshold', 0.5)
        self.threshold_alert = config.get('threshold_alert', 0.6)
        self.K = config.get('K', 3)  # Số cửa sổ liên tiếp vượt ngưỡng để báo động

        # Đồng bộ cửa sổ thời gian cố định (mặc định 2.0 giây, lấy mẫu đều 16 frames ~ 8 FPS)
        self.window_seconds = float(config.get('window_seconds', 2.0))
        self.num_frames = int(config.get('num_frames', 16))
        self.stride = int(config.get('stride', 4))
        self.frame_count = 0

        # Kết nối các module
        self.pose_module = pose_module
        self.rgb_model = rgb_model
        self.tracking_module = tracking_module
        self.decision_engine = decision_engine
        self.retention_mgr = retention_mgr

        # Bộ đệm lưu trữ (sẽ được resize động theo fps thật trong process_stream)
        self.frame_buffer = collections.deque(maxlen=max(self.num_frames, int(round(15 * self.window_seconds))))
        self.alert_counter = 0
        self.is_alerting = False

    def process_stream(self, frame_stream, fps=15, resolution=(640, 480)):
        """
        Xử lý luồng video trực tuyến theo dạng Generator.
        Đầu vào: frame_stream (Generator trả về từng frame BGR từ OpenCV/Streamlit).
        Đầu ra: Yield Tuple (frame, risk, is_alerting, pose_data) để UI Render trực tiếp.
        """
        safe_fps = float(fps) if (fps and fps > 1.0) else 15.0
        target_maxlen = max(self.num_frames, int(round(safe_fps * self.window_seconds)))
        if self.frame_buffer.maxlen != target_maxlen:
            self.frame_buffer = collections.deque(list(self.frame_buffer), maxlen=target_maxlen)

        for frame in frame_stream:
            self.frame_buffer.append(frame)
            self.frame_count += 1

            # Chỉ suy luận khi đủ tối thiểu num_frames và chạm mốc stride
            if len(self.frame_buffer) >= self.num_frames and (self.frame_count % self.stride == 0):
                buffer_list = list(self.frame_buffer)
                indices = np.linspace(0, len(buffer_list) - 1, self.num_frames, dtype=int)
                window = [buffer_list[i] for i in indices]

                # Thời gian thực giữa 2 frame liên tiếp trong cửa sổ 16-frame
                window_duration_s = max(len(buffer_list) - 1, 1) / safe_fps
                dt = window_duration_s / max(self.num_frames - 1, 1)

                # 1. Trích xuất Pose và Confidence (YOLOv8-Pose + ByteTrack)
                pose_data, pose_conf = self.pose_module.extract(window)

                # 2. Nhánh Pose-LSTM
                score_pose = self.pose_module.predict_pose(pose_data)

                # 3. Nhánh RGB (X3D-S / MoViNet)
                score_rgb = self.rgb_model.predict_rgb(window)

                # 4. Nhánh 7D Kinematics (chuẩn hóa theo dt và kích thước người)
                feats_7d = self.tracking_module.extract_features(pose_data, dt=dt)

                # 5. Gated Fusion
                risk, is_alerting_engine = self.decision_engine.gated_fusion(
                    score_rgb, score_pose, feats_7d, pose_conf
                )

                if is_alerting_engine and not self.is_alerting:
                    self.is_alerting = True
                    self.retention_mgr.save_suspicious_clip(buffer_list, safe_fps, resolution)
                elif not is_alerting_engine:
                    self.is_alerting = False

                self.retention_mgr.enforce_retention_policy()

                yield frame, risk, self.is_alerting, pose_data
            else:
                current_risk = getattr(self.decision_engine, 'ema_risk', 0.0)
                yield frame, current_risk, self.is_alerting, None