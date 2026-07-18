import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import os
import config

# 1. Load the raw preprocessed arrays
X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)

X_val = np.load('artifacts/X_val.npy').astype(np.float32)
y_val = np.load('artifacts/y_val.npy').astype(np.float32)

if os.path.exists('artifacts/X_tcga.npy'):
    X_tcga = np.load('artifacts/X_tcga.npy').astype(np.float32)
    y_tcga = np.load('artifacts/y_tcga.npy').astype(np.float32)
    
    # -------------------------------------------------------------
    # BATCH EFFECT FIX: RE-STANDARDIZE TCGA INDEPENDENTLY
    # -------------------------------------------------------------
    # Currently X_tcga has METABRIC's mean/std applied. 
    # Let's reverse it or just re-standardize the genomic part if we had raw data.
    # Actually, if we just fit_transform on X_tcga, we undo the shift!
    N_CLIN = len(config.CLINICAL_COLS)
    tcga_gen_scaler = StandardScaler()
    X_tcga[:, N_CLIN:] = tcga_gen_scaler.fit_transform(X_tcga[:, N_CLIN:])
    
    X_tcga_clin = torch.tensor(X_tcga[:, :N_CLIN])
    X_tcga_gen = torch.tensor(X_tcga[:, N_CLIN:])
    y_tcga_rec = y_tcga[:, 0]
else:
    print("TCGA not found.")

N_CLIN = len(config.CLINICAL_COLS)
N_GEN = X_train.shape[1] - N_CLIN

X_train_clin = torch.tensor(X_train[:, :N_CLIN])
X_train_gen = torch.tensor(X_train[:, N_CLIN:])
y_train_rec = torch.tensor(y_train[:, 0]).unsqueeze(1)

X_val_clin = torch.tensor(X_val[:, :N_CLIN])
X_val_gen = torch.tensor(X_val[:, N_CLIN:])
y_val_rec = y_val[:, 0]

class CleanNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.clin_encoder = nn.Sequential(nn.Linear(N_CLIN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.gen_encoder = nn.Sequential(nn.Linear(N_GEN, 32), nn.ReLU(), nn.BatchNorm1d(32)) # Removed heavy dropout
        self.shared = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.2)
        )
        self.out_rec = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, x_clin, x_gen):
        c = self.clin_encoder(x_clin)
        g = self.gen_encoder(x_gen)
        shared_feat = self.shared(torch.cat([c, g], dim=1))
        return self.out_rec(shared_feat)

model = CleanNet()
criterion = nn.BCELoss() # Removed arbitrary Focal Loss
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

train_loader = DataLoader(TensorDataset(X_train_clin, X_train_gen, y_train_rec), batch_size=32, shuffle=True)

print("Training Clean Net...")
for epoch in range(15):
    model.train()
    for batch_c, batch_g, batch_y in train_loader:
        optimizer.zero_grad()
        preds = model(batch_c, batch_g)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    preds_train = model(X_train_clin, X_train_gen).numpy()
    auc_train = roc_auc_score(y_train[:, 0], preds_train)
    
    preds_val = model(X_val_clin, X_val_gen).numpy()
    auc_val = roc_auc_score(y_val_rec, preds_val)
    
    preds_tcga = model(X_tcga_clin, X_tcga_gen).numpy()
    auc_tcga = roc_auc_score(y_tcga_rec, preds_tcga)

print(f"Train AUC: {auc_train:.4f}")
print(f"METABRIC Val AUC: {auc_val:.4f}")
print(f"TCGA Val AUC: {auc_tcga:.4f}")
