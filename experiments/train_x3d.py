"""
Fine-tune pretrained X3D-S on RWF-2000 using unified 2.0s / 16-frame windows
matching RealTimeInferenceLoop.
"""

import argparse
from pathlib import Path
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.models.x3d_backbone import X3DSBackbone


class RWF2000ClipDataset(Dataset):
    def __init__(
        self,
        rwf_root: Path,
        split: str = "train",
        window_seconds: float = 2.0,
        num_frames: int = 16,
        input_size: int = 182,
        augment: bool = False,
    ):
        self.samples = []
        self.window_seconds = window_seconds
        self.num_frames = num_frames
        self.input_size = input_size
        self.augment = augment

        for p in sorted(rwf_root.rglob("*")):
            if not p.is_file() or p.name.startswith("._"):
                continue
            if p.suffix.lower() not in {".avi", ".mp4", ".mov", ".mkv"}:
                continue
            parts_lower = [part.lower() for part in p.parts]
            if split == "train" and "train" not in parts_lower:
                continue
            if split == "val" and ("val" not in parts_lower and "test" not in parts_lower):
                continue

            parent_lower = p.parent.name.lower()
            if "nonfight" in parent_lower or "normal" in parent_lower:
                self.samples.append((p, 0.0))
            elif "fight" in parent_lower:
                self.samples.append((p, 1.0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vid_path, label = self.samples[idx]
        cap = cv2.VideoCapture(str(vid_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        win_frames = max(self.num_frames, int(round(self.window_seconds * fps)))
        if total_frames > win_frames:
            if self.augment:
                start_f = random.randint(0, total_frames - win_frames)
            else:
                start_f = (total_frames - win_frames) // 2
            end_f = start_f + win_frames - 1
        else:
            start_f = 0
            end_f = max(0, total_frames - 1)

        indices = np.linspace(start_f, end_f, self.num_frames, dtype=int) if total_frames > 0 else np.zeros(self.num_frames, dtype=int)
        frames = []
        for f_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (self.input_size, self.input_size))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        cap.release()

        if len(frames) == 0:
            frames = [np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8) for _ in range(self.num_frames)]
        while len(frames) < self.num_frames:
            frames.append(frames[-1])

        arr = np.array(frames[: self.num_frames], dtype=np.float32) / 255.0

        if self.augment:
            if random.random() < 0.5:
                arr = arr[:, :, ::-1, :].copy()
            brightness = random.uniform(0.85, 1.15)
            arr = np.clip(arr * brightness, 0.0, 1.0)

        # Kinetics-400 normalization
        arr = (arr - 0.45) / 0.225
        tensor = torch.from_numpy(arr).permute(3, 0, 1, 2)  # [3, T, H, W]
        return tensor, torch.tensor(label, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rwf-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/x3d_s_best.pth"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = RWF2000ClipDataset(args.rwf_root, split="train", augment=True)
    val_ds = RWF2000ClipDataset(args.rwf_root, split="val", augment=False)
    print(f"X3D-S Train videos: {len(train_ds)} | Val videos: {len(val_ds)} | Device: {device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = X3DSBackbone(pretrained=True, dropout=0.5).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x, return_logits=True)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]"):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True).unsqueeze(1)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x, return_logits=True)
                    val_loss += criterion(logits, y).item()
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)

        val_acc = 100.0 * correct / max(total, 1)
        print(f"Epoch {epoch}: TrainLoss={train_loss/max(len(train_loader),1):.4f} | ValLoss={val_loss/max(len(val_loader),1):.4f} | ValAcc={val_acc:.2f}%")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"  -> Saved new best X3D-S ({best_val_acc:.2f}%) to {args.out}")


if __name__ == "__main__":
    main()
