import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sksurv.metrics import concordance_index_censored
import os
import config

config.set_seed()

print("Loading Harmonized Survival Data...")
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_val = np.load('artifacts/survival_data/X_val.npy').astype(np.float32)
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

N_CLIN = len(config.CLINICAL_COLS)
N_GEN = X_train.shape[1] - N_CLIN

# Convert targets
def convert_y(y):
    event = torch.tensor(y['event'].tolist(), dtype=torch.float32)
    time = torch.tensor(y['time'].tolist(), dtype=torch.float32)
    return event, time

event_train, time_train = convert_y(y_train)
event_val, time_val = convert_y(y_val)
event_tcga, time_tcga = convert_y(y_tcga)

X_train_t = torch.tensor(X_train.tolist(), dtype=torch.float32)
X_val_t = torch.tensor(X_val.tolist(), dtype=torch.float32)
X_tcga_t = torch.tensor(X_tcga.tolist(), dtype=torch.float32)

def cox_ph_loss(risk_pred, time, event):
    # Sort by time (descending)
    idx = torch.argsort(time, descending=True)
    risk_pred = risk_pred[idx].squeeze()
    event = event[idx]
    
    # log(sum(exp(risk)))
    log_risk = torch.log(torch.cumsum(torch.exp(risk_pred), dim=0) + 1e-8)
    
    # Log likelihood for events
    uncensored_likelihood = risk_pred - log_risk
    loss = -torch.sum(uncensored_likelihood * event) / (torch.sum(event) + 1e-8)
    return loss

# ==============================================================
# DeepSurv (MLP)
# ==============================================================
class DeepSurv(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================
# FT-Transformer Survival (Simplified)
# ==============================================================
class FTTransformerSurv(nn.Module):
    def __init__(self, n_features, d_token=32, n_heads=4, n_layers=2):
        super().__init__()
        # Numerical feature tokenizer: W * x + b
        self.W = nn.Parameter(torch.randn(n_features, d_token))
        self.b = nn.Parameter(torch.randn(n_features, d_token))
        
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
            nn.Linear(d_token, 1)
        )
        
    def forward(self, x):
        # x: [batch, n_features]
        # tokens: [batch, n_features, d_token]
        tokens = x.unsqueeze(-1) * self.W.unsqueeze(0) + self.b.unsqueeze(0)
        
        # Add CLS token
        batch_size = x.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        
        # [batch, n_features + 1, d_token]
        x_seq = torch.cat([cls_tokens, tokens], dim=1)
        
        out_seq = self.transformer(x_seq)
        
        # Use CLS token for prediction
        cls_out = out_seq[:, 0, :]
        return self.head(cls_out)

def train_and_eval(model_name, model, lr=1e-3, epochs=50):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    dataset = TensorDataset(X_train_t, time_train, event_train)
    loader = DataLoader(dataset, batch_size=256, shuffle=True) # Large batch size needed for Cox loss!
    
    for epoch in range(epochs):
        model.train()
        for bx, bt, be in loader:
            optimizer.zero_grad()
            risk = model(bx)
            loss = cox_ph_loss(risk, bt, be)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        risk_val = model(X_val_t).squeeze().cpu().tolist()
        risk_tcga = model(X_tcga_t).squeeze().cpu().tolist()
        
    c_val = concordance_index_censored(y_val['event'], y_val['time'], risk_val)[0]
    c_tcga = concordance_index_censored(y_tcga['event'], y_tcga['time'], risk_tcga)[0]
    
    print(f"{model_name} - METABRIC Val C-Index: {c_val:.4f}")
    print(f"{model_name} - TCGA Val C-Index: {c_tcga:.4f}")

print("\n==============================================")
print("--- DEEP SURVIVAL BENCHMARK ---")
print("==============================================")
deep_surv = DeepSurv(X_train.shape[1])
train_and_eval("DeepSurv", deep_surv, lr=1e-3, epochs=40)

ft_surv = FTTransformerSurv(X_train.shape[1])
train_and_eval("FT-Transformer", ft_surv, lr=1e-3, epochs=40)
