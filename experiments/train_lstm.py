# train pose lstm model 

from tqdm import tqdm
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
    
    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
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
        for batch in tqdm(val_loader, desc=f"Validation"):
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

"""
(.venv) D:\My_Project\Violence-Detection>python -m experiments.train_lstm
--> [Train LSTM] Starting training on cpu...
Epoch [1/20] - Loss: 0.6165 | Val Acc: 0.6995 | Val F1: 0.7166
Epoch [2/20] - Loss: 0.5557 | Val Acc: 0.7522 | Val F1: 0.7517
Epoch [3/20] - Loss: 0.5215 | Val Acc: 0.7762 | Val F1: 0.7725
Epoch [4/20] - Loss: 0.4988 | Val Acc: 0.7757 | Val F1: 0.7835
Epoch [5/20] - Loss: 0.4831 | Val Acc: 0.7957 | Val F1: 0.7972
Epoch [6/20] - Loss: 0.4688 | Val Acc: 0.7892 | Val F1: 0.7966
Epoch [7/20] - Loss: 0.4525 | Val Acc: 0.8269 | Val F1: 0.8261
Epoch [8/20] - Loss: 0.4319 | Val Acc: 0.8271 | Val F1: 0.8187
Epoch [9/20] - Loss: 0.4191 | Val Acc: 0.8337 | Val F1: 0.8357
Epoch [10/20] - Loss: 0.4054 | Val Acc: 0.8331 | Val F1: 0.8332
Epoch [11/20] - Loss: 0.3925 | Val Acc: 0.8438 | Val F1: 0.8392
Epoch [12/20] - Loss: 0.3810 | Val Acc: 0.8528 | Val F1: 0.8442
Epoch [13/20] - Loss: 0.3702 | Val Acc: 0.8595 | Val F1: 0.8478
Epoch [14/20] - Loss: 0.3565 | Val Acc: 0.8619 | Val F1: 0.8545
Epoch [15/20] - Loss: 0.3506 | Val Acc: 0.8616 | Val F1: 0.8497
Epoch [16/20] - Loss: 0.3450 | Val Acc: 0.8641 | Val F1: 0.8592
Epoch [17/20] - Loss: 0.3298 | Val Acc: 0.8746 | Val F1: 0.8737
Epoch [18/20] - Loss: 0.3223 | Val Acc: 0.8605 | Val F1: 0.8569
Epoch [19/20] - Loss: 0.3150 | Val Acc: 0.8768 | Val F1: 0.8749
Epoch [20/20] - Loss: 0.3129 | Val Acc: 0.8839 | Val F1: 0.8780
"""