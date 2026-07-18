import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import os
import pandas as pd
import config

config.set_seed()

print("Loading Data for Domain Adversarial Training...")
X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)

X_tcga = np.load('artifacts/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/y_tcga.npy').astype(np.float32)

N_CLIN = len(config.CLINICAL_COLS)
N_GEN = X_train.shape[1] - N_CLIN

# Standardize TCGA to its own distribution as a preliminary batch fix
tcga_gen_scaler = StandardScaler()
X_tcga[:, N_CLIN:] = tcga_gen_scaler.fit_transform(X_tcga[:, N_CLIN:])

X_train_clin = torch.tensor(X_train[:, :N_CLIN])
X_train_gen = torch.tensor(X_train[:, N_CLIN:])
y_train_rec = torch.tensor(y_train[:, 0].reshape(-1, 1))

X_tcga_clin = torch.tensor(X_tcga[:, :N_CLIN])
X_tcga_gen = torch.tensor(X_tcga[:, N_CLIN:])
y_tcga_rec = y_tcga[:, 0]

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

class MultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.clin_encoder = nn.Sequential(nn.Linear(N_CLIN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.gen_encoder = nn.Sequential(nn.Linear(N_GEN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        
        self.shared = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.2)
        )
        
        # Recurrence Predictor
        self.out_rec = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        
        # Domain Discriminator (0 = METABRIC, 1 = TCGA)
        self.domain_classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(0.2),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x_clin, x_gen, alpha=None):
        c = self.clin_encoder(x_clin)
        g = self.gen_encoder(x_gen)
        shared_feat = self.shared(torch.cat([c, g], dim=1))
        
        rec_pred = self.out_rec(shared_feat)
        
        if alpha is not None:
            rev_feat = GradientReversalLayer.apply(shared_feat, alpha)
            domain_pred = self.domain_classifier(rev_feat)
            return rec_pred, domain_pred
            
        return rec_pred

model = MultiTaskNet()
optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
criterion_rec = nn.BCELoss()
criterion_domain = nn.BCELoss()

# DataLoaders
# We will iterate through both source (METABRIC) and target (TCGA)
batch_size = 32
source_loader = DataLoader(TensorDataset(X_train_clin, X_train_gen, y_train_rec), batch_size=batch_size, shuffle=True, drop_last=True)
target_loader = DataLoader(TensorDataset(X_tcga_clin, X_tcga_gen), batch_size=batch_size, shuffle=True, drop_last=True)

print("Training Domain Adversarial Network...")
epochs = 20

for epoch in range(epochs):
    model.train()
    
    len_dataloader = min(len(source_loader), len(target_loader))
    source_iter = iter(source_loader)
    target_iter = iter(target_loader)
    
    for i in range(len_dataloader):
        p = float(i + epoch * len_dataloader) / epochs / len_dataloader
        alpha = 2. / (1. + np.exp(-10 * p)) - 1 # Schedule alpha from 0 to 1
        
        # Source Data (METABRIC)
        src_c, src_g, src_y = next(source_iter)
        domain_label_src = torch.zeros(batch_size, 1)
        
        # Target Data (TCGA)
        tgt_c, tgt_g = next(target_iter)
        domain_label_tgt = torch.ones(batch_size, 1)
        
        optimizer.zero_grad()
        
        # Source Forward
        rec_pred_src, domain_pred_src = model(src_c, src_g, alpha=alpha)
        loss_rec = criterion_rec(rec_pred_src, src_y)
        loss_domain_src = criterion_domain(domain_pred_src, domain_label_src)
        
        # Target Forward
        _, domain_pred_tgt = model(tgt_c, tgt_g, alpha=alpha)
        loss_domain_tgt = criterion_domain(domain_pred_tgt, domain_label_tgt)
        
        # Total Loss
        loss_domain = loss_domain_src + loss_domain_tgt
        total_loss = loss_rec + loss_domain
        
        total_loss.backward()
        optimizer.step()

X_val = np.load('artifacts/X_val.npy').astype(np.float32)
y_val = np.load('artifacts/y_val.npy').astype(np.float32)

X_val_clin = torch.tensor(X_val[:, :N_CLIN])
X_val_gen = torch.tensor(X_val[:, N_CLIN:])
y_val_rec = y_val[:, 0]

print("\nEvaluating Zero-Shot on Validation Sets...")
model.eval()
with torch.no_grad():
    preds_val = model(X_val_clin, X_val_gen).numpy()
    auc_val = roc_auc_score(y_val_rec, preds_val)
    print(f"✅ METABRIC Validation AUC: {auc_val:.4f}")

    preds_tcga = model(X_tcga_clin, X_tcga_gen).numpy()
    auc_tcga = roc_auc_score(y_tcga_rec, preds_tcga)
    print(f"✅ TCGA External Validation AUC: {auc_tcga:.4f}")

torch.save(model.state_dict(), 'artifacts/best_model.pth')
