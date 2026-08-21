# train pose lstm model 

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.utils.dataset import MultiDatasetManager
from src.models.pose_lstm import RobustPoseLSTM
from sklearn.metrics import accuracy_score, f1_score

METADATA_PATH = "data/metadata/metadata.csv"
BATCH_SIZE = 64
LR = 3e-4
EPOCHS = 20
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_dataset = MultiDatasetManager(METADATA_PATH, split='train')
val_dataset = MultiDatasetManager(METADATA_PATH, split='val')

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = RobustPoseLSTM(input_dim=510).to(DEVICE)
criterion = nn.BCELoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print(f"--> [Train LSTM] Starting training on {DEVICE}...")

for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0.0
    
    for batch in train_loader:  
        poses = batch['pose'].to(DEVICE) # [B, 16, 10, 17, 3]
        labels = batch['label'].to(DEVICE).unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(poses)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_train_loss += loss.item()
        
    # Valid Loop
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            poses = batch['pose'].to(DEVICE)
            labels = batch['label'].to(DEVICE).unsqueeze(1)
            outputs = model(poses)
            
            preds = (outputs >= 0.5).int()
            all_preds.extend(preds.cpu().squeeze().tolist())
            all_labels.extend(labels.int().cpu().squeeze().tolist())
            
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {total_train_loss/len(train_loader):.4f} | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")

torch.save(model.state_dict(), "outputs/lstm_multi_dataset.pth")