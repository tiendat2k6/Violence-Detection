import argparse
import os
import cv2
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.models.inference_service import InferenceService
from src.interaction_engine import InteractionFeatureExtractor
from src.decision_engine import GatedDecisionEngine


def read_rgb_window_frames(video_path: str, start_time: float, end_time: float, num_frames: int = 16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(start_time * fps)))
    end_f = min(max(start_f, total - 1), int(round(end_time * fps)))
    indices = np.linspace(start_f, end_f, num_frames, dtype=int)

    frames = []
    for f_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames if len(frames) > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str, default="data/metadata/metadata_clean.csv")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--sample-size", type=int, default=800)
    parser.add_argument("--dt", type=float, default=2.0 / 15.0)
    args = parser.parse_args()

    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    model_cfg = cfg.get("model", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    service = InferenceService(
        rgb_arch=model_cfg.get("rgb_arch", "x3d_s"),
        rgb_weights_path=model_cfg.get("rgb_weights", "outputs/x3d_s_best.pth"),
        pose_weights_path=model_cfg.get("pose_weights", "outputs/lstm_multi_dataset.pth"),
        device=device,
    )
    extractor = InteractionFeatureExtractor()
    decision_engine = GatedDecisionEngine({**cfg.get("interaction_model", {})})

    df = pd.read_csv(args.metadata)
    if "split" not in df.columns:
        raise ValueError(f"{args.metadata} must contain 'split' column.")

    # Use val split with GroupKFold by video_id so fusion is calibrated without leakage from train
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if args.sample_size and args.sample_size < len(val_df):
        val_df = val_df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    X_scores, y_labels, groups = [], [], []
    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Extracting Fusion Scores"):
            pose_path = str(row["pose_path"]).strip()
            video_path = str(row["video_path"]).strip()
            if not os.path.exists(pose_path) or not os.path.exists(video_path):
                continue

            frames = read_rgb_window_frames(video_path, float(row["start_time"]), float(row["end_time"]))
            if frames is None:
                continue

            pose_data = np.load(pose_path)
            s_pose = float(service.predict_pose(pose_data))
            s_rgb = float(service.predict_rgb(frames))
            feats_7d = extractor.extract_features(pose_data, dt=args.dt)
            s_inter = float(decision_engine._compute_score_interaction(feats_7d))

            raw_lbl = str(row["label"]).strip().lower()
            label = 1 if ("fight" in raw_lbl and "non" not in raw_lbl) else 0
            X_scores.append([s_rgb, s_pose, s_inter])
            y_labels.append(label)
            groups.append(row["video_id"])

    X_scores = np.asarray(X_scores, dtype=np.float64)
    y_labels = np.asarray(y_labels, dtype=np.int64)
    groups = np.asarray(groups)

    print(f"RGB score std={X_scores[:, 0].std():.4f}, Pose std={X_scores[:, 1].std():.4f}, Inter std={X_scores[:, 2].std():.4f}")

    # Cross-validated evaluation grouped by video_id
    gkf = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y_labels))
    for tr_idx, te_idx in gkf.split(X_scores, y_labels, groups):
        fold_clf = LogisticRegression(class_weight="balanced", max_iter=500)
        fold_clf.fit(X_scores[tr_idx], y_labels[tr_idx])
        oof_probs[te_idx] = fold_clf.predict_proba(X_scores[te_idx])[:, 1]

    oof_preds = (oof_probs >= 0.5).astype(int)
    print("\n===== 5-FOLD VIDEO-GROUPED FUSION (OOF) =====")
    print(f"OOF Accuracy : {accuracy_score(y_labels, oof_preds) * 100:.2f}%")
    print(f"OOF F1-Score : {f1_score(y_labels, oof_preds):.4f}")
    print(f"OOF ROC-AUC  : {roc_auc_score(y_labels, oof_probs):.4f}")

    final_clf = LogisticRegression(class_weight="balanced", max_iter=500)
    final_clf.fit(X_scores, y_labels)

    cfg["fusion_weights"] = {
        "w_rgb": round(float(final_clf.coef_[0][0]), 4),
        "w_pose": round(float(final_clf.coef_[0][1]), 4),
        "w_interaction": round(float(final_clf.coef_[0][2]), 4),
        "b": round(float(final_clf.intercept_[0]), 4),
    }
    with open(args.config, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"Updated fusion_weights in {args.config}: {cfg['fusion_weights']}")


if __name__ == "__main__":
    main()
