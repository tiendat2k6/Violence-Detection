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

    def _compute_score_interaction(self, vector_interaction):
        """
        Gộp 7 đặc trưng thô (đơn vị/khoảng khác nhau) thành 1 điểm rủi ro trong [0,1].
        Thứ tự vector (đúng theo interaction_engine.py):
            [joint_vel, center_vel, min_dist, max_rel_vel,
             max_overlap, sudden_approach, group_density]

        Trước đây hàm này chỉ làm np.mean(vector_interaction) thô:
        - min_dist tính bằng PIXEL (có thể ~vài trăm) áp đảo hoàn toàn 5/7 đặc trưng
          còn lại (đang ở thang 0-1 hoặc số đếm nhỏ) khi lấy trung bình.
        - min_dist càng LỚN (càng xa nhau, càng AN TOÀN) lại càng kéo điểm lên,
          tức là ngược chiều với ý nghĩa "rủi ro".
        Nên ở đây: chuẩn hoá từng đặc trưng về [0,1] và đảo chiều min_dist trước khi gộp.
        """
        v = np.asarray(vector_interaction, dtype=float).flatten()
        if v.shape[0] != 7:
            # fallback an toàn nếu lỡ nhận vector sai shape, không để hàm chết
            return float(np.clip(np.mean(v), 0.0, 1.0)) if v.size else 0.0

        joint_vel, center_vel, min_dist, max_rel_vel, max_overlap, sudden_approach, group_density = v

        joint_vel_n = self._saturate(joint_vel, self.ref_velocity)
        center_vel_n = self._saturate(center_vel, self.ref_velocity)
        rel_vel_n = self._saturate(max_rel_vel, self.ref_velocity)
        proximity_n = 1.0 - self._saturate(min_dist, self.ref_distance)  # gần nhau -> điểm cao
        overlap_n = float(np.clip(max_overlap, 0.0, 1.0))                # đã là IoU, sẵn 0-1
        sudden_n = float(np.clip(sudden_approach, 0.0, 1.0))              # đã là 0/1
        density_n = self._saturate(group_density, self.ref_density)

        normalized = np.array([joint_vel_n, center_vel_n, proximity_n, rel_vel_n,
                                overlap_n, sudden_n, density_n])
        return float(np.mean(normalized))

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