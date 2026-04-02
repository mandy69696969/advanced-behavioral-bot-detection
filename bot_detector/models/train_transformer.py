import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
import sys
from sklearn.metrics import roc_auc_score

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

MAX_SEQ_LEN = 256

class MouseSequenceDataset(Dataset):
    def __init__(self, pickle_path, max_len=MAX_SEQ_LEN):
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        self.sessions = data['events']
        self.labels = data['labels']
        self.max_len = max_len

    def __len__(self):
        return len(self.sessions)

    def __getitem__(self, idx):
        events = self.sessions[idx]
        # Filter mousemove only
        mm_events = [e for e in events if e['ev'] == 'mm']
        
        # Features: [dt_norm, x_norm, y_norm, vx, vy]
        seq = []
        last_t = mm_events[0]['t'] if mm_events else 0
        last_x = mm_events[0]['x'] if mm_events else 0
        last_y = mm_events[0]['y'] if mm_events else 0
        
        for e in mm_events:
            dt = (e['t'] - last_t) / 1000.0
            x_norm = e['x'] / 1280.0
            y_norm = e['y'] / 720.0
            vx = (e['x'] - last_x) / (e['t'] - last_t + 1e-6) / 500.0
            vy = (e['y'] - last_y) / (e['t'] - last_t + 1e-6) / 500.0
            seq.append([dt, x_norm, y_norm, vx, vy])
            last_t, last_x, last_y = e['t'], e['x'], e['y']
            
        seq = seq[:self.max_len]
        mask = [False] * len(seq) + [True] * (self.max_len - len(seq))
        while len(seq) < self.max_len:
            seq.append([0, 0, 0, 0, 0])
            
        return torch.FloatTensor(seq), torch.BoolTensor(mask), torch.FloatTensor([self.labels[idx]])

class MouseTransformer(nn.Module):
    def __init__(self, input_dim=5, d_model=64, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, 
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
    def forward(self, x, mask):
        h = self.input_proj(x) + self.pos_encoding
        # TransformerEncoder takes src_key_padding_mask
        h = self.transformer(h, src_key_padding_mask=mask)
        # Mean pooling over non-masked tokens
        # We'll just pool over the whole sequence for simplicity as it's a fixed length here
        # but masked tokens are zeroed out in attention anyway.
        pooled = h.mean(dim=1)
        return torch.sigmoid(self.classifier(pooled))

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    train_ds = MouseSequenceDataset('bot_detector/data/train_raw.pkl')
    val_ds = MouseSequenceDataset('bot_detector/data/val_raw.pkl')
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    
    model = MouseTransformer().to(device)
    
    # Calculate pos_weight
    labels = np.array(train_ds.labels)
    pos_weight = torch.tensor([np.sum(labels == 0) / np.sum(labels == 1)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) # Use logits loss for stability, but model has sigmoid. 
    # Actually if model has sigmoid, use BCELoss.
    criterion = nn.BCELoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    
    best_val_auc = 0
    
    print("Training Transformer...")
    for epoch in range(10):
        model.train()
        total_loss = 0
        for x, mask, y in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x, mask)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step()
        
        # Validation
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, mask, y in val_loader:
                x, mask, y = x.to(device), mask.to(device), y.to(device)
                out = model(x, mask)
                all_preds.extend(out.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                
        val_auc = roc_auc_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/30 - Loss: {total_loss/len(train_loader):.4f} - Val AUC: {val_auc:.4f}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), 'bot_detector/models/transformer_model.pt')
            
    print(f"Best Val AUC: {best_val_auc:.4f}")

if __name__ == '__main__':
    train()
