import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.ensemble import RandomSurvivalForest
import torch
import torch.nn as nn
from lifelines import CoxPHFitter

import warnings
warnings.filterwarnings("ignore")

print("Loading Data for KM Plots...")
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/survival_data/y_train.npy')
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

class DeepSurv(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x)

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

print("Training DeepSurv...")
torch.manual_seed(42)
np.random.seed(42)
ds = DeepSurv(X_train.shape[1])
opt = torch.optim.Adam(ds.parameters(), lr=1e-3, weight_decay=1e-4)
from torch.utils.data import DataLoader, TensorDataset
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
    risk_tcga = ds(X_tcga_t).squeeze().cpu().tolist()
risk_tcga = np.array(risk_tcga)

median_risk = np.median(risk_tcga)
high_risk = risk_tcga > median_risk

T = y_tcga['time']
E = y_tcga['event']

results = logrank_test(T[high_risk], T[~high_risk], event_observed_A=E[high_risk], event_observed_B=E[~high_risk])

# Calculate Hazard Ratio using CoxPH
cph = CoxPHFitter()
df_hr = pd.DataFrame({'T': T, 'E': E, 'high_risk': high_risk.astype(int)})
cph.fit(df_hr, duration_col='T', event_col='E')
hr = cph.hazard_ratios_["high_risk"]
hr_ci_lower = np.exp(cph.confidence_intervals_.iloc[0, 0])
hr_ci_upper = np.exp(cph.confidence_intervals_.iloc[0, 1])

kmf_high = KaplanMeierFitter()
kmf_low = KaplanMeierFitter()

plt.figure(figsize=(10, 7))
kmf_high.fit(T[high_risk], event_observed=E[high_risk], label="High Risk")
kmf_high.plot_survival_function(color='red')

kmf_low.fit(T[~high_risk], event_observed=E[~high_risk], label="Low Risk")
kmf_low.plot_survival_function(color='blue')

plt.title("DeepSurv TCGA External Validation Kaplan-Meier Stratification")
plt.xlabel("Time (Months)")
plt.ylabel("Survival Probability")
plt.text(0.4, 0.2, f"Log-rank p-value: {results.p_value:.2e}\nHazard Ratio: {hr:.2f} (95% CI: {hr_ci_lower:.2f}-{hr_ci_upper:.2f})", transform=plt.gca().transAxes, fontsize=12)
plt.savefig("artifacts/km_plot_tcga.png")
print(f"Log-rank p-value: {results.p_value:.2e}")
print(f"Hazard Ratio: {hr:.2f} (95% CI: {hr_ci_lower:.2f}-{hr_ci_upper:.2f})")
print("Saved KM plot to artifacts/km_plot_tcga.png")
