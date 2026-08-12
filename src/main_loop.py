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
        for frame in frame_stream:
            self.frame_buffer.append(frame)
            
            if len(self.frame_buffer) >= 15:
                window = list(self.frame_buffer)[-15:]
                
                # 1. Trích xuất Pose và Confidence
                pose_data, pose_conf = self.pose_module.extract(window)
                
                # 2. Tính score từ nhánh Pose-LSTM (ĐÃ BỔ SUNG BƯỚC NÀY)
                score_pose = self.pose_module.predict_pose(pose_data)
                
                # 3. Tính score từ nhánh MoViNet RGB
                score_rgb = self.rgb_model.predict(window)
                
                # 4. Trích xuất đặc trưng 7D
                score_interaction = self.tracking_module.extract_features(pose_data)
                
                # 5. Gated Fusion (Truyền đúng 4 tham số chuẩn: score_rgb, score_pose, score_interaction, pose_conf)
                # BÓC TÁCH ĐỦ RISK VÀ IS_ALERTING:
                risk, is_alerting = self.decision_engine.gated_fusion(
                    score_rgb, score_pose, score_interaction, pose_conf
                )
                
                # 6. Smoothing & Alert
                if risk > self.threshold_alert:
                    self.alert_counter += 1
                else:
                    self.alert_counter = max(0, self.alert_counter - 1)
                
                if self.alert_counter >= self.K and not self.is_alerting:
                    self.is_alerting = True
                    self.retention_mgr.save_suspicious_clip(self.frame_buffer, fps, resolution)
                elif self.alert_counter == 0:
                    self.is_alerting = False
                
                self.retention_mgr.enforce_retention_policy()
                
                yield frame, risk, self.is_alerting, pose_data
            else:
                yield frame, 0.0, False, None