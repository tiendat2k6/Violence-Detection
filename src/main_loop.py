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
        Nhiệm vụ: Kết nối và điều phối đồng bộ toàn bộ 5 modules của các thành viên trong nhóm.
        """
        self.threshold = config.get('threshold', 0.5)
        self.threshold_alert = config.get('threshold_alert', 0.6)
        self.K = config.get('K', 5) # Số cửa sổ liên tiếp vượt ngưỡng để báo động
        
        # 🟢 [BỔ SUNG STRIDE ĐỂ GIẢI PHÓNG CPU/GPU]:
        # Cứ mỗi 3 frames mới thì tiến hành Inference 1 lần (Stride = 3).
        # Giúp giảm 66% tải tính toán, tăng FPS từ 3-4 FPS lên 15+ FPS mượt mà.
        self.stride = config.get('stride', 3)
        self.frame_count = 0
        
        # Kết nối các module của đồng đội
        self.pose_module = pose_module        # Module của ĐỨC (InferenceService - YOLOv8-Pose)
        self.rgb_model = rgb_model            # Module của ANH (MoViNet-A0 Backbone)
        self.tracking_module = tracking_module# Module 7D của ĐẠT (Interaction Feature Extractor)
        self.decision_engine = decision_engine# Module Fusion của ĐẠT (Gated Decision Engine)
        self.retention_mgr = retention_mgr    # Module Lưu trữ của KHANG (Retention Manager)
        
        # Bộ đệm lưu trữ
        self.frame_buffer = collections.deque(maxlen=45) # Giữ tối đa 45 frames (~3 giây video ở 15 FPS)
        self.alert_counter = 0
        self.is_alerting = False


    def process_stream(self, frame_stream, fps=15, resolution=(640, 480)):
        """
        Xử lý luồng video trực tuyến theo dạng Generator.
        Đầu vào: frame_stream (Generator trả về từng bức ảnh frame BGR từ OpenCV/Streamlit).
        Đầu ra: Yield Tuple (frame, risk, is_alerting, pose_data) để UI Render trực tiếp.
        """
        for frame in frame_stream:
            # Đẩy frame mới vừa đọc vào bộ đệm đĩa xoay vòng
            self.frame_buffer.append(frame)
            self.frame_count += 1
            
            # 🟢 [SỬA LỖI DỮ LIỆU & BƯỚC NHẢY STRIDE]:
            # 1. Đổi từ >= 15 thành >= 16 frames: Khớp chính xác 100% với input tiêu chuẩn của MoViNet & PoseLSTM.
            # 2. Điều kiện (self.frame_count % self.stride == 0): Chỉ gọi AI tính toán khi chạm mốc Stride.
            if len(self.frame_buffer) >= 16 and (self.frame_count % self.stride == 0):
                # Lấy mẫu 16 frames cách đều trong toàn bộ bộ đệm (tối đa 45 frames)
                buffer_list = list(self.frame_buffer)
                indices = np.linspace(0, len(buffer_list) - 1, 16, dtype=int)
                window = [buffer_list[i] for i in indices]
                
                # 1. Trích xuất Pose và Confidence (YOLOv8-Pose + ByteTrack gán ID)
                # Trả về pose_data [16, 10, 17, 3] và độ tin cậy trung bình pose_conf
                pose_data, pose_conf = self.pose_module.extract(window)
                
                # 2. Tính score từ nhánh Pose-LSTM (Chuỗi khung xương thời gian)
                score_pose = self.pose_module.predict_pose(pose_data)
                
                # 3. Tính score từ nhánh MoViNet RGB (Không gian - Thời gian 3D-CNN)
                score_rgb = self.rgb_model.predict(window)
                
                # 4. Trích xuất đặc trưng 7D (Vận tốc, Khoảng cách sát rạt, Mật độ nhóm từ Module của ĐẠT)
                score_interaction = self.tracking_module.extract_features(pose_data)
                
                # 5. Debug log để kiểm tra các score riêng lẻ trước khi Fusion
                print(f"[DEBUG STREAMS] RGB: {score_rgb:.2f} | Pose: {score_pose:.2f} | Inter: {score_interaction}")
                
                # 6. Gated Fusion (Truyền 4 tham số chuẩn: score_rgb, score_pose, score_interaction, pose_conf)
                # Decision Engine tự động lọc mượt EMA và tích lũy cửa sổ K để trả về `is_alerting_engine`
                risk, is_alerting_engine = self.decision_engine.gated_fusion(
                    score_rgb, score_pose, score_interaction, pose_conf
                )
                
                # 7. Smoothing & Alert (SỬA LỖI ĐẾM K HAI LẦN)
                # Sử dụng trực tiếp trạng thái `is_alerting_engine` từ Decision Engine.
                # Loại bỏ việc đếm thủ công `alert_counter` bị trùng lặp khiến báo động bị trễ gấp đôi.
                if is_alerting_engine and not self.is_alerting:
                    self.is_alerting = True
                    # Gọi RetentionManager đóng gói và lưu clip 45 frames nghi ngờ xuống đĩa
                    self.retention_mgr.save_suspicious_clip(list(self.frame_buffer), fps, resolution)
                elif not is_alerting_engine:
                    self.is_alerting = False
                
                # Tự động quét và loại bỏ các file clip đã quá hạn lưu trữ quy định
                self.retention_mgr.enforce_retention_policy()
                
                # Trao trả kết quả tính toán tức thì cho giao diện UI hiển thị
                yield frame, risk, self.is_alerting, pose_data
            else:
                # 🟢 KHI CHƯA CHẠM MỐC STRIDE HOẶC CHƯA ĐỦ 16 FRAMES:
                # Giữ nguyên chỉ số rủi ro EMA gần nhất để thanh Meter trên UI Streamlit không bị giật về 0.0
                current_risk = getattr(self.decision_engine, 'ema_risk', 0.0)
                yield frame, current_risk, self.is_alerting, None