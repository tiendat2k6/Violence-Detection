import collections
import numpy as np
import time

class RealTimeInferenceLoop:
    def __init__(self, config, pose_module, rgb_model, tracking_module, decision_engine, retention_mgr):
        self.threshold = config.get('threshold', 0.5)
        self.threshold_alert = config.get('threshold_alert', 0.6)
        self.K = config.get('K', 5) # Số cửa sổ liên tiếp vượt ngưỡng để báo động
        
        # Kết nối các module của đồng đội
        self.pose_module = pose_module        # Module của ĐỨC
        self.rgb_model = rgb_model            # Module của ANH
        self.tracking_module = tracking_module# Module của ĐẠT
        self.decision_engine = decision_engine# Module của ĐẠT
        self.retention_mgr = retention_mgr    # Module của KHANG
        
        # Bộ đệm lưu trữ
        self.frame_buffer = collections.deque(maxlen=45) # Giả lập chứa ~2-3 giây video
        self.alert_counter = 0
        self.is_alerting = False

    def process_stream(self, frame_stream, fps=15, resolution=(640, 480)):
        """
        Vòng lặp xử lý chính nhận frame liên tục từ Stream/Webcam
        """
        for frame in frame_stream:
            # Đức làm mờ mặt trực tiếp trên frame thô ở bước này để bảo vệ quyền riêng tư
            # frame_blurred = self.pose_module.blur_faces(frame)
            self.frame_buffer.append(frame)
            
            # Cửa sổ trượt trích xuất khi đủ frame (Ví dụ: mỗi 15 frames ~ 1 giây)
            if len(self.frame_buffer) >= 15:
                window = list(self.frame_buffer)[-15:] # Lấy 15 frames gần nhất
                
                # 1. Gọi module của ĐỨC lấy Pose data và confidence score
                pose_data, pose_conf = self.pose_module.extract(window)
                
                # 2. Gọi module của ANH lấy điểm số nhánh RGB
                score_rgb = self.rgb_model.predict(window)
                
                # 3. Gọi module của ĐẠT lấy đặc trưng tương tác và tính toán Fusion Risk
                score_interaction = self.tracking_module.get_interaction(pose_data)
                
                # Gated Late Fusion tính toán ra Risk tổng hợp cuối cùng
                risk = self.decision_engine.gated_fusion(
                    score_rgb, pose_data, score_interaction, pose_conf
                )
                
                # 4. Logic Smoothing & Alert bằng cửa sổ trượt K
                if risk > self.threshold_alert:
                    self.alert_counter += 1
                else:
                    self.alert_counter = max(0, self.alert_counter - 1)
                
                # Kích hoạt trạng thái Alert và đóng gói clip
                if self.alert_counter >= self.K and not self.is_alerting:
                    self.is_alerting = True
                    self.retention_mgr.save_suspicious_clip(self.frame_buffer, fps, resolution)
                elif self.alert_counter == 0:
                    self.is_alerting = False
                
                # Thực hiện kiểm tra định kỳ dọn dẹp bộ nhớ lưu trữ
                self.retention_mgr.enforce_retention_policy()
                
                yield frame, risk, self.is_alerting, pose_data
            else:
                yield frame, 0.0, False, None