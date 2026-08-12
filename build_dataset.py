from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from .clip_sampler import generate_windows
from .face_blur import FaceBlur
from .metadata_generator import SourceSpec, SourceVideo, discover_videos
from .pose_module import PoseTracker
from .tracking import save_track_cache
from .video_normalizer import probe_video, read_window_frames, write_rgb_clip

METADATA_COLUMNS = [
    "video_id",
    "source_dataset",
    "clip_id",
    "start_time",
    "end_time",
    "label",
    "fps",
    "resolution",
    "pose_path",
    "track_path",
    "rgb_clip_path",
]


def parse_source(value: str) -> SourceSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must use SOURCE_DATASET=INPUT_ROOT[,label=LABEL][,split=SPLIT]")
    name, remainder = value.split("=", 1)
    if not name or not remainder:
        raise argparse.ArgumentTypeError("source dataset and input root must be non-empty")
    parts = remainder.split(",")
    input_root = Path(parts[0])
    options: dict[str, str] = {}
    for option in parts[1:]:
        if "=" not in option:
            raise argparse.ArgumentTypeError(f"invalid source option {option!r}; expected key=value")
        key, opt_value = option.split("=", 1)
        if key not in {"label", "split"}:
            raise argparse.ArgumentTypeError(f"unsupported source option {key!r}")
        options[key] = opt_value
    return SourceSpec(
        source_dataset=name,
        input_root=input_root,
        default_label=options.get("label"),
        default_split=options.get("split", ""),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build preprocessed school violence dataset clips")
    parser.add_argument("--source", action="append", type=parse_source, required=True)
    parser.add_argument("--target-fps", type=int, choices=[15, 20], default=15)
    parser.add_argument("--target-size", type=int, choices=[224, 256, 320], default=224)
    parser.add_argument("--window-lengths", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0, 5.0])
    parser.add_argument("--stride", type=float, default=0.5)
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/metadata"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--pose-model", choices=["rtmo", "rtmpose"], default="rtmo")
    parser.add_argument("--pose-size", choices=["s", "m", "l"], default="m")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-persons", type=int, default=10)
    parser.add_argument("--face-blur", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pose", action="store_true")
    parser.add_argument("--max-videos", type=int)
    return parser


def _relative_posix(path: Path) -> str:
    return path.as_posix()


def _output_paths(processed_dir: Path, video: SourceVideo, clip_id: str) -> tuple[Path, Path, Path]:
    rgb_path = processed_dir / "rgb_clips" / video.source_dataset / video.video_id / f"{clip_id}.mp4"
    pose_path = processed_dir / "pose" / video.source_dataset / video.video_id / f"{clip_id}_pose.npy"
    track_path = processed_dir / "tracks" / video.source_dataset / video.video_id / f"{clip_id}_tracks.npz"
    return rgb_path, pose_path, track_path


def _write_csv(rows: list[dict[str, object]], output_path: Path, columns: Sequence[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(output_path)


def _existing_outputs_ok(rgb_path: Path, pose_path: Path, track_path: Path, skip_pose: bool) -> bool:
    if skip_pose:
        return rgb_path.exists()
    return rgb_path.exists() and pose_path.exists() and track_path.exists()


def _load_or_extract_pose(
    pose_tracker: PoseTracker,
    frames: Sequence[np.ndarray],
    pose_path: Path,
    overwrite: bool,
) -> np.ndarray:
    if not overwrite and pose_path.exists():
        return np.load(pose_path)
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    pose_data = pose_tracker.extract(frames)
    np.save(pose_path, pose_data)
    return pose_data


def build_dataset(args: argparse.Namespace) -> int:
    videos = discover_videos(args.source)
    if args.max_videos is not None:
        if args.max_videos < 0:
            raise ValueError("--max-videos must be non-negative")
        videos = videos[: args.max_videos]

    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    if args.face_blur and args.skip_pose:
        raise ValueError("FACE_BLUR requires pose extraction; set SKIP_POSE=False")

    pose_tracker = None
    if not args.skip_pose:
        pose_tracker = PoseTracker(
            model_name=args.pose_model, size=args.pose_size, device=args.device, max_persons=args.max_persons
        )
    face_blur = FaceBlur() if args.face_blur else None

    rows: list[dict[str, object]] = []
    iterator = tqdm(videos, desc="videos")
    for video in iterator:
        try:
            info = probe_video(video.path)
            windows = generate_windows(
                video.video_id,
                info.duration_seconds,
                args.target_fps,
                args.target_size,
                window_lengths=args.window_lengths,
                stride=args.stride,
            )
        except Exception as exc:
            print(f"skipping video {video.path}: {exc}", file=sys.stderr)
            continue

        for window in windows:
            rgb_path, pose_path, track_path = _output_paths(args.processed_dir, video, window.clip_id)
            try:
                if args.overwrite or not _existing_outputs_ok(rgb_path, pose_path, track_path, args.skip_pose):
                    frames = read_window_frames(video.path, window, args.target_size)
                    pose_data = None
                    if not args.skip_pose:
                        assert pose_tracker is not None
                        pose_data = _load_or_extract_pose(pose_tracker, frames, pose_path, args.overwrite)
                        if args.overwrite or not track_path.exists():
                            save_track_cache(pose_data, track_path)
                    if face_blur is not None:
                        assert pose_data is not None
                        frames = [
                            face_blur.apply(frame, pose_data[frame_index])
                            for frame_index, frame in enumerate(frames)
                        ]
                    if args.overwrite or not rgb_path.exists():
                        write_rgb_clip(frames, rgb_path, window.fps)

                rows.append(
                    {
                        "video_id": video.video_id,
                        "source_dataset": video.source_dataset,
                        "clip_id": window.clip_id,
                        "start_time": window.start_ms / 1000.0,
                        "end_time": window.end_ms / 1000.0,
                        "label": video.label,
                        "fps": window.fps,
                        "resolution": args.target_size,
                        "pose_path": "" if args.skip_pose else _relative_posix(pose_path),
                        "track_path": "" if args.skip_pose else _relative_posix(track_path),
                        "rgb_clip_path": _relative_posix(rgb_path),
                    }
                )
            except Exception as exc:
                print(f"skipping clip {window.clip_id} from {video.path}: {exc}", file=sys.stderr)
                continue

    _write_csv(rows, args.metadata_dir / "metadata.csv", METADATA_COLUMNS)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return build_dataset(args)


if __name__ == "__main__":
    raise SystemExit(main())