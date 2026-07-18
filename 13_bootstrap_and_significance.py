import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import scipy.stats as stats

import warnings
warnings.filterwarnings("ignore")

print("Loading Data...")
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

X_train_t = torch.tensor(X_train.tolist(), dtype=torch.float32)
X_tcga_t = torch.tensor(X_tcga.tolist(), dtype=torch.float32)

def convert_y(y):
    event = torch.tensor(y['event'].tolist(), dtype=torch.float32)
    time = torch.tensor(y['time'].tolist(), dtype=torch.float32)
    return event, time

event_train, time_train = convert_y(y_train)

def cox_ph_loss(risk_pred, time, event):
    idx = torch.argsort(time, descending=True)
    risk_pred = risk_pred[idx].squeeze()
    event = event[idx]
    log_risk = torch.log(torch.cumsum(torch.exp(risk_pred), dim=0) + 1e-8)
    loss = -torch.sum((risk_pred - log_risk) * event) / (torch.sum(event) + 1e-8)
    return loss

class DeepSurv(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x)

print("Training RSF...")
rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, max_features='sqrt', n_jobs=-1, random_state=42)
rsf.fit(X_train, y_train)
rsf_risk = rsf.predict(X_tcga)

print("Training DeepSurv...")
torch.manual_seed(42)
np.random.seed(42)
ds = DeepSurv(X_train.shape[1])
opt = optim.Adam(ds.parameters(), lr=1e-3, weight_decay=1e-4)
loader = DataLoader(TensorDataset(X_train_t, time_train, event_train), batch_size=256, shuffle=True)
for epoch in range(40):
    ds.train()
    for bx, bt, be in loader:
        opt.zero_grad()
        loss = cox_ph_loss(ds(bx), bt, be)
        loss.backward()
        opt.step()
ds.eval()
with torch.no_grad():
    ds_risk = ds(X_tcga_t).squeeze().cpu().tolist()
ds_risk = np.array(ds_risk)

N_BOOTSTRAPS = 1000
print(f"\nComputing {N_BOOTSTRAPS} Bootstraps for 95% CIs on TCGA...")

rsf_boot = []
ds_boot = []
diff_boot = []

n_samples = len(y_tcga)
np.random.seed(42)

for i in range(N_BOOTSTRAPS):
    idx = np.random.choice(n_samples, n_samples, replace=True)
    y_b = y_tcga[idx]
    
    if y_b['event'].sum() == 0 or y_b['event'].sum() == n_samples:
        continue
        
    try:
        c_rsf = concordance_index_censored(y_b['event'], y_b['time'], rsf_risk[idx])[0]
        c_ds = concordance_index_censored(y_b['event'], y_b['time'], ds_risk[idx])[0]
        
        rsf_boot.append(c_rsf)
        ds_boot.append(c_ds)
        diff_boot.append(c_ds - c_rsf)
    except Exception as e:
        continue

ci_rsf = np.percentile(rsf_boot, [2.5, 97.5])
ci_ds = np.percentile(ds_boot, [2.5, 97.5])

print(f"\n--- BOOTSTRAP 95% CONFIDENCE INTERVALS ---")
print(f"RSF TCGA C-Index:      {np.mean(rsf_boot):.4f}  95% CI: [{ci_rsf[0]:.4f}, {ci_rsf[1]:.4f}]")
print(f"DeepSurv TCGA C-Index: {np.mean(ds_boot):.4f}  95% CI: [{ci_ds[0]:.4f}, {ci_ds[1]:.4f}]")

diff_boot = np.array(diff_boot)
p_val = min(np.mean(diff_boot < 0), np.mean(diff_boot > 0)) * 2

print(f"\n--- SIGNIFICANCE TESTING ---")
print(f"DeepSurv vs RSF difference: {np.mean(diff_boot):.4f}")
print(f"Two-sided p-value: {p_val:.4f}")
if p_val < 0.05:
    print("Conclusion: The difference between DeepSurv and RSF is statistically significant.")
else:
    print("Conclusion: No significant difference was observed between DeepSurv and RSF.")
