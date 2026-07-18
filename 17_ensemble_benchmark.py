import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")
import config

# Load Data
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_val = np.load('artifacts/survival_data/X_val.npy').astype(np.float32)
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

# PyTorch DeepSurv
class DeepSurv(nn.Module):
    def __init__(self, in_features):
        super(DeepSurv, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

def cox_ph_loss(risk, events, times):
    risk = risk.squeeze()
    idx = torch.argsort(times, descending=True)
    risk = risk[idx]
    events = events[idx]
    exp_risk = torch.exp(risk)
    cum_exp_risk = torch.cumsum(exp_risk, dim=0)
    log_risk = torch.log(cum_exp_risk + 1e-7)
    uncensored_likelihood = risk - log_risk
    loss = -torch.sum(uncensored_likelihood * events) / (torch.sum(events) + 1e-7)
    return loss

def train_deepsurv(X_tr, y_tr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    events = torch.FloatTensor(y_tr['event'].tolist())
    times = torch.FloatTensor(y_tr['time'].tolist())
    inputs = torch.FloatTensor(X_tr.tolist())
    dataset = TensorDataset(inputs, events, times)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    model = DeepSurv(X_tr.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    model.train()
    
    for epoch in range(40):
        for b_x, b_e, b_t in loader:
            optimizer.zero_grad()
            risk = model(b_x)
            loss = cox_ph_loss(risk, b_e, b_t)
            loss.backward()
            optimizer.step()
    return model

def predict_deepsurv(model, X):
    model.eval()
    with torch.no_grad():
        preds = model(torch.FloatTensor(X.tolist())).squeeze()
        return np.array(preds.tolist())

seeds = [42, 123, 777, 2023, 2024, 2025, 3407, 4000, 5000, 9999]
results = {'Ensemble A (Z-score)': [], 'Ensemble B (Rank)': [], 'Ensemble C (Stacking)': []}

print("Starting Ensemble Benchmark...")
for seed in seeds:
    config.set_seed(seed)
    
    # 1. Train RSF
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=15, 
                               max_features="sqrt", n_jobs=1, random_state=seed)
    rsf.fit(X_train, y_train)
    rsf_val = rsf.predict(X_val)
    rsf_tcga = rsf.predict(X_tcga)
    
    # 2. Train DeepSurv
    ds = train_deepsurv(X_train, y_train, seed)
    ds_val = predict_deepsurv(ds, X_val)
    ds_tcga = predict_deepsurv(ds, X_tcga)
    
    # --- Ensemble A: Z-Score ---
    z_scaler_rsf = StandardScaler().fit(rsf_val.reshape(-1, 1))
    z_scaler_ds = StandardScaler().fit(ds_val.reshape(-1, 1))
    
    z_rsf_val = z_scaler_rsf.transform(rsf_val.reshape(-1, 1)).squeeze()
    z_ds_val = z_scaler_ds.transform(ds_val.reshape(-1, 1)).squeeze()
    
    best_a, best_alpha = -1, 0
    for alpha in np.linspace(0, 1, 11):
        ens_val = alpha * z_rsf_val + (1 - alpha) * z_ds_val
        c_val = concordance_index_censored(y_val['event'], y_val['time'], ens_val)[0]
        if c_val > best_a: best_a, best_alpha = c_val, alpha
        
    z_rsf_tcga = z_scaler_rsf.transform(rsf_tcga.reshape(-1, 1)).squeeze()
    z_ds_tcga = z_scaler_ds.transform(ds_tcga.reshape(-1, 1)).squeeze()
    ens_a_tcga = best_alpha * z_rsf_tcga + (1 - best_alpha) * z_ds_tcga
    c_tcga_a = concordance_index_censored(y_tcga['event'], y_tcga['time'], ens_a_tcga)[0]
    results['Ensemble A (Z-score)'].append(c_tcga_a)
    
    # --- Ensemble B: Rank Normalization ---
    # Rank between 0 and 1
    rank_rsf_val = rankdata(rsf_val) / len(rsf_val)
    rank_ds_val = rankdata(ds_val) / len(ds_val)
    
    best_b, best_alpha_b = -1, 0
    for alpha in np.linspace(0, 1, 11):
        ens_val = alpha * rank_rsf_val + (1 - alpha) * rank_ds_val
        c_val = concordance_index_censored(y_val['event'], y_val['time'], ens_val)[0]
        if c_val > best_b: best_b, best_alpha_b = c_val, alpha
        
    # To apply rank normalization to test set, we map test predictions to train/val percentiles
    def apply_rank(train_preds, test_preds):
        return np.array([(train_preds < p).mean() for p in test_preds])
        
    rank_rsf_tcga = apply_rank(rsf_val, rsf_tcga)
    rank_ds_tcga = apply_rank(ds_val, ds_tcga)
    ens_b_tcga = best_alpha_b * rank_rsf_tcga + (1 - best_alpha_b) * rank_ds_tcga
    c_tcga_b = concordance_index_censored(y_tcga['event'], y_tcga['time'], ens_b_tcga)[0]
    results['Ensemble B (Rank)'].append(c_tcga_b)
    
    # --- Ensemble C: Logistic Stacking (CoxPH) ---
    X_stack_val = np.column_stack((rsf_val, ds_val))
    X_stack_tcga = np.column_stack((rsf_tcga, ds_tcga))
    
    cox_stack = CoxPHSurvivalAnalysis()
    cox_stack.fit(X_stack_val, y_val)
    ens_c_tcga = cox_stack.predict(X_stack_tcga)
    c_tcga_c = concordance_index_censored(y_tcga['event'], y_tcga['time'], ens_c_tcga)[0]
    results['Ensemble C (Stacking)'].append(c_tcga_c)
    
    print(f"Seed {seed}: Ens A: {c_tcga_a:.4f} | Ens B: {c_tcga_b:.4f} | Ens C: {c_tcga_c:.4f}")

print("\n=== Ensemble Results on TCGA ===")
for name, res in results.items():
    print(f"{name}: {np.mean(res):.4f} ± {np.std(res):.4f}")
