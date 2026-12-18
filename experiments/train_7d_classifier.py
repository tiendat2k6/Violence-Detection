import argparse
import os
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score

from src.interaction_engine import InteractionFeatureExtractor


def parse_label(raw_label) -> int:
    s = str(raw_label).strip().lower()
    return 1 if ("fight" in s and "non" not in s) else 0


def extract_split(df: pd.DataFrame, extractor: InteractionFeatureExtractor, dt: float):
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="7D features"):
        pose_path = str(row["pose_path"]).strip()
        if not os.path.exists(pose_path):
            continue
        try:
            pose_data = np.load(pose_path)
            feats = extractor.extract_features(pose_data, dt=dt)
            X.append(feats)
            y.append(parse_label(row["label"]))
        except Exception:
            continue
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str, default="data/metadata/metadata_clean.csv")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--dt", type=float, default=2.0 / 15.0)
    args = parser.parse_args()

    df = pd.read_csv(args.metadata)
    if "split" not in df.columns:
        raise ValueError(f"{args.metadata} must contain 'split' column.")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    extractor = InteractionFeatureExtractor()
    X_train, y_train = extract_split(train_df, extractor, args.dt)
    X_val, y_val = extract_split(val_df, extractor, args.dt)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(X_train_s, y_train)

    val_probs = clf.predict_proba(X_val_s)[:, 1]
    val_preds = clf.predict(X_val_s)

    print("\n===== 7D KINEMATICS (LEAK-FREE VAL) =====")
    print(f"Accuracy : {accuracy_score(y_val, val_preds) * 100:.2f}%")
    print(f"F1-Score : {f1_score(y_val, val_preds):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_val, val_probs):.4f}")
    print(classification_report(y_val, val_preds, target_names=["NonFight", "Fight"]))

    # Save weights & scaler into config.yaml
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    cfg["interaction_model"] = {
        "inter_weights": [round(float(w), 6) for w in clf.coef_[0]],
        "inter_bias": round(float(clf.intercept_[0]), 6),
        "inter_mean": [round(float(m), 6) for m in scaler.mean_],
        "inter_std": [round(float(s), 6) for s in scaler.scale_],
    }
    with open(args.config, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    print(f"Updated interaction_model in {args.config}")


if __name__ == "__main__":
    main()
