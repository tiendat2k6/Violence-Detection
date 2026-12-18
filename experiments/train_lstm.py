import argparse
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.utils.dataset import MultiDatasetManager
from src.models.pose_lstm import RobustPoseLSTM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=str, default="data/metadata/metadata_clean.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/lstm_multi_dataset.pth"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = MultiDatasetManager(args.metadata, split="train")
    val_dataset = MultiDatasetManager(args.metadata, split="val")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = RobustPoseLSTM().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"--> [Train Pose-LSTM] Train: {len(train_dataset)} | Val: {len(val_dataset)} | Device: {device}")
    best_val_f1 = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]"):
            poses = batch["pose"].to(device)
            labels = batch["label"].to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(poses, return_logits=True)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss.item()
        scheduler.step()

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                poses = batch["pose"].to(device)
                labels = batch["label"].to(device).unsqueeze(1)
                probs = model(poses)
                preds = (probs >= 0.5).int()
                all_preds.extend(preds.cpu().view(-1).tolist())
                all_labels.extend(labels.int().cpu().view(-1).tolist())

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        print(f"Epoch [{epoch}/{args.epochs}] - Loss: {total_train_loss/max(len(train_loader),1):.4f} | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")

        if f1 >= best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), args.out)
            print(f"  -> Saved best Pose-LSTM (Val F1={best_val_f1:.4f}) to {args.out}")


if __name__ == "__main__":
    main()
