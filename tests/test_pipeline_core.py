import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.decision_engine import GatedDecisionEngine
from src.interaction_engine import InteractionFeatureExtractor
from src.main_loop import RealTimeInferenceLoop
from src.models.inference_service import InferenceService
from src.models.pose_lstm import RobustPoseLSTM
from src.utils.dataset import MultiDatasetManager


class TestPipelineCore(unittest.TestCase):
    def test_pose_lstm_slot_and_translation_invariance(self):
        torch.manual_seed(0)
        model = RobustPoseLSTM()
        model.eval()

        x = torch.zeros(1, 16, 10, 17, 3)
        x[:, :, 0, :, :2] = torch.rand(1, 16, 17, 2) * 50.0 + 40.0
        x[:, :, 0, :, 2] = 0.9
        x[:, :, 1, :, :2] = torch.rand(1, 16, 17, 2) * 50.0 + 120.0
        x[:, :, 1, :, 2] = 0.85

        with torch.no_grad():
            out_orig = model(x).item()

        x_perm = torch.zeros_like(x)
        x_perm[:, :, 7] = x[:, :, 0]
        x_perm[:, :, 3] = x[:, :, 1]
        with torch.no_grad():
            out_perm = model(x_perm).item()
        self.assertLess(abs(out_orig - out_perm), 1e-5)

        x_shift = x.clone()
        x_shift[:, :, :2, :, 0] += 25.0
        x_shift[:, :, :2, :, 1] -= 15.0
        with torch.no_grad():
            out_shift = model(x_shift).item()
        self.assertLess(abs(out_orig - out_shift), 1e-5)

    def test_interaction_extractor_time_and_scale_invariance(self):
        extractor = InteractionFeatureExtractor()
        pose = np.zeros((16, 10, 17, 3), dtype=np.float32)
        for t in range(16):
            pose[t, 0, :, 0] = 40.0 + t * 2.0
            pose[t, 0, :, 1] = np.linspace(40.0, 140.0, 17)
            pose[t, 0, :, 2] = 0.9
            pose[t, 1, :, 0] = 160.0 - t * 2.0
            pose[t, 1, :, 1] = np.linspace(40.0, 140.0, 17)
            pose[t, 1, :, 2] = 0.9

        f1 = extractor.extract_features(pose, dt=0.1)
        f2 = extractor.extract_features(pose, dt=0.2)
        self.assertEqual(f1.shape, (7,))
        self.assertTrue(np.isclose(f1[0], 2.0 * f2[0], rtol=1e-4))
        self.assertTrue(np.isclose(f1[1], 2.0 * f2[1], rtol=1e-4))

    def test_inference_service_predict_rgb_tensor_and_frames(self):
        svc = InferenceService(rgb_arch="movinet_a0", device=torch.device("cpu"))
        t1 = torch.zeros(1, 3, 16, 224, 224)
        t2 = torch.ones(1, 3, 16, 224, 224)
        s1 = svc.predict_rgb(t1)
        s2 = svc.predict_rgb(t2)
        self.assertTrue(0.0 <= s1 <= 1.0)
        self.assertTrue(0.0 <= s2 <= 1.0)
        self.assertNotEqual(s1, s2)

        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(16)]
        s_frames = svc.predict_rgb(frames)
        self.assertTrue(0.0 <= s_frames <= 1.0)

    def test_decision_engine_confidence_gating_and_reset(self):
        engine = GatedDecisionEngine(
            {"w_rgb": 1.0, "w_pose": 2.0, "w_interaction": 1.0, "b": -2.0, "K": 2, "threshold": 0.5, "alpha": 1.0}
        )
        risk_high_conf, _ = engine.gated_fusion(0.8, 0.9, np.zeros(7), pose_conf=0.9)
        engine.reset()
        risk_low_conf, _ = engine.gated_fusion(0.8, 0.9, np.zeros(7), pose_conf=0.05)
        self.assertGreater(risk_high_conf, risk_low_conf)

    def test_main_loop_dynamic_fps_buffer(self):
        class DummyModule:
            def extract(self, w):
                return np.zeros((16, 10, 17, 3), dtype=np.float32), 0.9
            def predict_pose(self, p):
                return 0.1
            def predict_rgb(self, w):
                return 0.1

        class DummyTracker:
            def extract_features(self, p, dt=0.133):
                return np.zeros(7, dtype=np.float32)

        class DummyRetention:
            def save_suspicious_clip(self, *a, **kw): pass
            def enforce_retention_policy(self): pass

        loop = RealTimeInferenceLoop(
            config={"window_seconds": 2.0, "num_frames": 16, "stride": 4},
            pose_module=DummyModule(),
            rgb_model=DummyModule(),
            tracking_module=DummyTracker(),
            decision_engine=GatedDecisionEngine({}),
            retention_mgr=DummyRetention(),
        )
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(70)]
        list(loop.process_stream(iter(frames), fps=30.0))
        self.assertEqual(loop.frame_buffer.maxlen, 60)

    def test_dataset_rejects_missing_split(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "no_split.csv"
            pd.DataFrame([{"video_id": "v1", "label": "Fight", "pose_path": ""}]).to_csv(csv_path, index=False)
            with self.assertRaises(ValueError):
                MultiDatasetManager(str(csv_path), split="train")


if __name__ == "__main__":
    unittest.main()
