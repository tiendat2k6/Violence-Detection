"""
Build clean, leak-free pose cache using YOLOv8n-pose + ByteTrack with a unified
2.0s / 16-frame (~8 FPS) window matching RealTimeInferenceLoop.

Preserves RWF-2000 native train/val splits strictly at video_id level.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO


def discover_rwf_videos(rwf_root: Path):
    items = []
    for p in sorted(rwf_root.rglob("*")):
        if not p.is_file() or p.name.startswith("._"):
            continue
        if p.suffix.lower() not in {".avi", ".mp4", ".mov", ".mkv"}:
            continue
        parts_lower = [part.lower() for part in p.parts]
        if "train" in parts_lower:
            split = "train"
        elif "val" in parts_lower or "test" in parts_lower:
            split = "val"
        else:
            continue

        parent_lower = p.parent.name.lower()
        if "nonfight" in parent_lower or "normal" in parent_lower:
            label = "NonFight"
        elif "fight" in parent_lower:
            label = "Fight"
        else:
            continue

        video_id = f"rwf_{split}_{p.stem}"
        items.append((video_id, "rwf_2000", split, label, p))
    return items


def discover_hard_negatives(hard_neg_dir: Path):
    items = []
    if not hard_neg_dir.exists():
        return items
    for p in sorted(hard_neg_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".avi", ".mp4", ".mov", ".mkv"}:
            continue
        items.append((f"hn_{p.stem}", "hard_negative", "hard_negative", "NonFight", p))
    return items


def extract_video_windows(
    video_path: Path,
    pose_model: YOLO,
    device: str,
    window_seconds: float = 2.0,
    num_frames: int = 16,
    stride_seconds: float = 1.0,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        cap.release()
        return []

    duration = total_frames / fps
    win_frames = max(num_frames, int(round(window_seconds * fps)))
    stride_frames = max(1, int(round(stride_seconds * fps)))

    # Read all frames resized to 224x224 once so sliding windows share decoding
    frames_224 = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_224.append(cv2.resize(frame, (224, 224)))
    cap.release()

    if len(frames_224) < num_frames:
        return []

    # Run ByteTrack once across the video at ~8 FPS? No, run per window with fresh tracker
    # or run across the whole video and slice. Running across sampled ~8 FPS frames is fast
    # and matches streaming inference!
    starts = list(range(0, max(1, len(frames_224) - win_frames + 1), stride_frames))
    if not starts:
        starts = [0]

    windows_out = []
    for start_f in starts:
        end_f = min(len(frames_224), start_f + win_frames)
        indices = np.linspace(start_f, end_f - 1, num_frames, dtype=int)

        pose_buf = np.zeros((num_frames, 10, 17, 3), dtype=np.float32)
        id_to_slot = {}
        next_slot = 0

        # Reset tracker per independent clip window
        if getattr(pose_model, "predictor", None) is not None:
            pose_model.predictor.trackers = []

        for t_idx, f_idx in enumerate(indices):
            res = pose_model.track(
                frames_224[f_idx],
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
                conf=0.25,
                device=device,
            )[0]
            if res.boxes is not None and res.boxes.id is not None and res.keypoints is not None:
                track_ids = res.boxes.id.int().cpu().numpy()
                kpts = res.keypoints.data.cpu().numpy()
                for idx, t_id in enumerate(track_ids):
                    if t_id not in id_to_slot:
                        if next_slot < 10:
                            id_to_slot[t_id] = next_slot
                            next_slot += 1
                        else:
                            oldest = next(iter(id_to_slot))
                            id_to_slot[t_id] = id_to_slot.pop(oldest)
                    pose_buf[t_idx, id_to_slot[t_id]] = kpts[idx]

        start_s = start_f / fps
        end_s = min(duration, end_f / fps)
        windows_out.append((start_s, end_s, pose_buf))

    return windows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwf-root", type=Path, required=True)
    parser.add_argument("--hard-negative-dir", type=Path, default=Path("data/hard_negative"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed_clean/pose"))
    parser.add_argument("--metadata-out", type=Path, default=Path("data/metadata/metadata_clean.csv"))
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--stride-seconds", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    videos = discover_rwf_videos(args.rwf_root) + discover_hard_negatives(args.hard_negative_dir)
    if not videos:
        raise RuntimeError(f"No videos found under {args.rwf_root}")

    pose_model = YOLO("yolov8n-pose.pt")
    rows = []

    for video_id, source_ds, split, label, v_path in tqdm(videos, desc="Extracting clean pose"):
        windows = extract_video_windows(
            v_path,
            pose_model,
            device=args.device,
            window_seconds=args.window_seconds,
            num_frames=args.num_frames,
            stride_seconds=args.stride_seconds,
        )
        for w_idx, (start_s, end_s, pose_buf) in enumerate(windows):
            clip_id = f"{video_id}_w{w_idx:03d}"
            pose_path = args.out_dir / split / f"{clip_id}_pose.npy"
            pose_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(pose_path, pose_buf)

            rows.append({
                "video_id": video_id,
                "source_dataset": source_ds,
                "split": split,
                "clip_id": clip_id,
                "start_time": round(start_s, 3),
                "end_time": round(end_s, 3),
                "label": label,
                "video_path": v_path.as_posix(),
                "pose_path": pose_path.as_posix(),
            })

    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.metadata_out, index=False)
    print(f"Saved {len(rows)} clean pose clips to {args.metadata_out}")


if __name__ == "__main__":
    main()
