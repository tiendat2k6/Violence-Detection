# Bộ não ra quyết định cuối cùng (Decision Engine) 
# gộp 3 luồng dữ liệu RGB, Pose, Interaction thành 1 điểm rủi ro duy nhất

import numpy as np

class GatedDecisionEngine:
    def __init__(self, config):
        self.w_rgb = config.get('w_rgb', 0.4)
        self.w_pose = config.get('w_pose', 0.4)
        self.w_interaction = config.get('w_interaction', 0.2)
        self.b = config.get('b', -0.5)

        self.alpha = config.get('alpha', 0.3)
        self.K = config.get('K', 3)
        self.threshold = config.get('threshold', 0.6)

        # --- Tham số chuẩn hoá cho vector_interaction (7 giá trị thô, đơn vị/khoảng khác nhau) ---
        # ref_velocity: vận tốc (pixel/frame) mà tại đó điểm rủi ro do vận tốc ~ 0.5
        # ref_distance: khoảng cách (pixel) mà tại đó điểm rủi ro do khoảng cách ~ 0.5
        # ref_density : số cặp người-gần-nhau mà tại đó điểm rủi ro do mật độ ~ 0.5
        # Đây là giá trị mặc định tạm (placeholder) — CẦN tune lại bằng tập Validation
        # thật (bàn với Khang lúc calibrate threshold, hoặc Anh lúc train_fusion).
        self.ref_velocity = config.get('ref_velocity', 20.0)
        self.ref_distance = config.get('ref_distance', 100.0)
        self.ref_density = config.get('ref_density', 5.0)

        self.ema_risk = 0.0
        self.consecutive_windows = 0

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _saturate(self, x, ref):
        """[0, +inf) -> [0, 1). x càng lớn càng gần 1. ref càng lớn thì bão hoà càng chậm."""
        x = max(0.0, float(x))
        ref = max(1e-6, float(ref))
        return x / (x + ref)

    import numpy as np


    def _compute_score_interaction(self, vector_interaction):
        """
        Quy đổi vector 7 đặc trưng động học (7D Kinematics) thành điểm xác suất bạo lực s_inter in [0.0, 1.0].
        Sử dụng mô hình Logistic Regression đã được tối ưu hóa trên toàn bộ 18k mẫu dữ liệu.
        
        Thứ tự 7 đặc trưng trong vector_interaction:
            v[0]: joint_vel       - Vận tốc trung bình của 17 khớp xương (pixel/frame)
            v[1]: center_vel      - Vận tốc di chuyển của trọng tâm cơ thể (pixel/frame)
            v[2]: min_dist        - Khoảng cách ngắn nhất giữa 2 người gần nhau nhất (pixel)
            v[3]: max_rel_vel     - Vận tốc tương đối lớn nhất giữa các cặp đối tượng
            v[4]: max_overlap     - Chỉ số chồng lấn Bounding Box lớn nhất (IoU: 0.0 -> 1.0)
            v[5]: sudden_approach - Cờ báo hiệu áp sát đột ngột (0.0 hoặc 1.0)
            v[6]: group_density   - Mật độ đám đông (số cặp người đứng gần < 100px)
        """
        # 1. Ép kiểu dữ liệu về mảng 1D float để tránh lỗi sai lệch kích thước
        v = np.asarray(vector_interaction, dtype=float).flatten()
        
        # Guard Clause: Kiểm tra đúng 7 chiều đặc trưng, nếu thiếu/lỗi thì trả về 0.0 an toàn
        if v.shape[0] != 7:
            return 0.0

        # 2. Bộ trọng số tối ưu (Weights) học được từ 18,237 mẫu thực nghiệm
        # Ý nghĩa vật lý của từng trọng số:
        #   + 1.4821 (joint_vel)       : Khớp vung mạnh -> TĂNG mạnh nguy cơ bạo lực
        #   - 0.9941 (center_vel)      : Cả người chạy nhanh -> GIẢM nguy cơ (chống nhầm với chạy bộ/thể thao)
        #   + 0.0002 (min_dist)        : Trọng số nhỏ do khoảng cách tính bằng pixel (vài trăm px)
        #   + 0.0845 (max_rel_vel)     : Vận tốc tương đối giữa 2 người tăng -> TĂNG nhẹ nguy cơ
        #   + 1.9650 (max_overlap)     : Va chạm thân thể/IoU đè lên nhau -> TĂNG CỰC MẠNH nguy cơ
        #   - 2.0497 (sudden_approach) : Triệt tiêu các cú lướt qua nhau nhanh nhưng không va chạm
        #   - 0.0050 (group_density)   : Tránh phạt nhầm khi đứng tụ tập đông người nhưng đứng yên
        weights = np.array([1.4821, -0.9941, 0.0002, 0.0845, 1.9650, -2.0497, -0.0050])
        
        # Hệ số chặn (Bias): Giá trị âm giúp giữ mức điểm mặc định ở mức an toàn khi không có ẩu đả
        bias = -1.2566

        # 3. Tính toán giá trị Logit tuyến tính z = w1*v1 + w2*v2 + ... + w7*v7 + bias
        z = float(np.dot(v, weights) + bias)
        
        # 4. Giới hạn giá trị z trong khoảng [-500, 500] để chống lỗi tràn số (Overflow) khi tính hàm exp
        z_clipped = np.clip(z, -500.0, 500.0)
        
        # 5. Đưa qua hàm kích hoạt Sigmoid để ép điểm số về khoảng xác suất chuẩn [0.0, 1.0]
        score = 1.0 / (1.0 + np.exp(-z_clipped))
        
        return float(score)
        

    def gated_fusion(self, score_rgb, score_pose, score_interaction, pose_conf=1.0):
        # Ép kiểu dữ liệu về float thuần tránh lỗi array truth value
        s_rgb = float(np.squeeze(score_rgb)) if score_rgb is not None else 0.0
        s_pose = float(np.squeeze(score_pose)) if score_pose is not None else 0.0
        p_conf = float(np.squeeze(pose_conf)) if pose_conf is not None else 1.0

        # Gọi hàm chuẩn hóa 7D gốc của Đạt
        s_inter = self._compute_score_interaction(score_interaction)

        # Adaptive Logic: Nếu pose_conf < 0.4 (bị che khuất), chuyển 90% trọng số pose sang RGB
        w_rgb_eff = self.w_rgb
        w_pose_eff = self.w_pose
        if p_conf < 0.4:
            w_rgb_eff += self.w_pose * 0.9
            w_pose_eff *= 0.1

        # Tính toán hợp nhất tuyến tính có trọng số + Sigmoid
        z = (w_rgb_eff * s_rgb) + (w_pose_eff * s_pose) + (self.w_interaction * s_inter) + self.b
        raw_risk = float(self.sigmoid(z))

        # Lọc mượt EMA
        self.ema_risk = float(self.alpha * raw_risk + (1 - self.alpha) * self.ema_risk)

        # Đếm cửa sổ tích lũy K
        is_alerting = False
        if self.ema_risk > self.threshold:
            self.consecutive_windows += 1
            if self.consecutive_windows >= self.K:
                is_alerting = True
        else:
            self.consecutive_windows = max(0, self.consecutive_windows - 1)

        return self.ema_risk, is_alerting