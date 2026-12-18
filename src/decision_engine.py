import numpy as np


class GatedDecisionEngine:
    def __init__(self, config):
        self.w_rgb = float(config.get('w_rgb', 1.0))
        self.w_pose = float(config.get('w_pose', 1.0))
        self.w_interaction = float(config.get('w_interaction', 0.5))
        self.b = float(config.get('b', -1.25))

        self.alpha = float(config.get('alpha', 0.5))
        self.K = int(config.get('K', 3))
        self.threshold = float(config.get('threshold', 0.6))

        # Learned 7D Kinematics logistic regression parameters (optional StandardScaler)
        default_inter_w = [0.6, -0.3, -0.4, 0.5, 1.2, 0.5, 0.1]
        self.inter_weights = np.asarray(config.get('inter_weights', default_inter_w), dtype=np.float64)
        self.inter_bias = float(config.get('inter_bias', -0.5))
        inter_mean = config.get('inter_mean', None)
        inter_std = config.get('inter_std', None)
        self.inter_mean = np.asarray(inter_mean, dtype=np.float64) if inter_mean is not None else None
        self.inter_std = np.asarray(inter_std, dtype=np.float64) if inter_std is not None else None

        self.ema_risk = 0.0
        self.consecutive_windows = 0

    def reset(self):
        self.ema_risk = 0.0
        self.consecutive_windows = 0

    @staticmethod
    def sigmoid(x):
        x_clipped = np.clip(x, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-x_clipped))

    def _compute_score_interaction(self, vector_interaction):
        """
        Convert 7D kinematic feature vector (or precomputed float score) into s_inter in [0.0, 1.0].
        """
        if isinstance(vector_interaction, (int, float, np.floating)):
            return float(np.clip(vector_interaction, 0.0, 1.0))

        v = np.asarray(vector_interaction, dtype=np.float64).flatten()
        if v.shape[0] == 1:
            return float(np.clip(v[0], 0.0, 1.0))
        if v.shape[0] != 7:
            return 0.0

        if self.inter_mean is not None and self.inter_std is not None:
            safe_std = np.where(self.inter_std > 1e-6, self.inter_std, 1.0)
            v = (v - self.inter_mean) / safe_std

        z = float(np.dot(v, self.inter_weights) + self.inter_bias)
        return float(self.sigmoid(z))

    def gated_fusion(self, score_rgb, score_pose, score_interaction, pose_conf=1.0):
        s_rgb = float(np.squeeze(score_rgb)) if score_rgb is not None else 0.5
        s_pose = float(np.squeeze(score_pose)) if score_pose is not None else 0.5
        p_conf = float(np.squeeze(pose_conf)) if pose_conf is not None else 1.0

        s_inter = self._compute_score_interaction(score_interaction)

        # Smooth confidence-aware gating:
        # When pose quality is low (occlusion / no skeleton detected), attenuate pose & 7D
        # contributions smoothly toward neutral without distorting RGB's learned logit scale.
        conf_scale = float(np.clip(p_conf / 0.35, 0.1, 1.0))
        w_pose_eff = self.w_pose * conf_scale
        w_inter_eff = self.w_interaction * conf_scale

        z = (self.w_rgb * s_rgb) + (w_pose_eff * s_pose) + (w_inter_eff * s_inter) + self.b
        raw_risk = float(self.sigmoid(z))

        self.ema_risk = float(self.alpha * raw_risk + (1.0 - self.alpha) * self.ema_risk)

        is_alerting = False
        if self.ema_risk > self.threshold:
            self.consecutive_windows += 1
            if self.consecutive_windows >= self.K:
                is_alerting = True
        else:
            self.consecutive_windows = max(0, self.consecutive_windows - 1)

        return self.ema_risk, is_alerting
