import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
from scipy.stats import rankdata
import config
import warnings
warnings.filterwarnings("ignore")

# Load Data
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_val = np.load('artifacts/survival_data/X_val.npy').astype(np.float32)
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

# Load Tuned Params
with open('artifacts/survival_data/best_deepsurv_params.json', 'r') as f:
    best_params = json.load(f)

class TunedDeepSurv(nn.Module):
    def __init__(self, in_features, hidden_dims, dropout_rate, input_dropout_rate):
        super(TunedDeepSurv, self).__init__()
        layers = []
        layers.append(nn.Dropout(input_dropout_rate))
        prev_dim = in_features
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.LeakyReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

def cox_ph_loss(risk_pred, event, time):
    idx = torch.argsort(time, descending=True)
    risk_pred = risk_pred[idx].squeeze()
    event = event[idx]
    log_risk = torch.log(torch.cumsum(torch.exp(risk_pred), dim=0) + 1e-8)
    uncensored_likelihood = risk_pred - log_risk
    loss = -torch.sum(uncensored_likelihood * event) / (torch.sum(event) + 1e-8)
    return loss

def train_deepsurv(X_tr, y_tr, seed, params):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    hidden_dims = [params[f'hidden_dim_{i}'] for i in range(params['n_layers'])]
    
    events = torch.FloatTensor(y_tr['event'].tolist())
    times = torch.FloatTensor(y_tr['time'].tolist())
    inputs = torch.FloatTensor(X_tr.tolist())
    dataset = TensorDataset(inputs, events, times)
    loader = DataLoader(dataset, batch_size=params['batch_size'], shuffle=True)
    
    model = TunedDeepSurv(X_tr.shape[1], hidden_dims, params['dropout_rate'], params['input_dropout_rate'])
    optimizer = optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    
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

def apply_rank(train_preds, test_preds):
    return np.array([(train_preds < p).mean() for p in test_preds])

seeds = [42, 123, 777, 2023, 2024, 2025, 3407, 4000, 5000, 9999]
results = {'Tuned DeepSurv': [], 'Ensemble B (Rank)': []}

print("Evaluating Tuned DeepSurv + Ensemble...")
for seed in seeds:
    config.set_seed(seed)
    
    # 1. Train RSF
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=15, 
                               max_features="sqrt", n_jobs=1, random_state=seed)
    rsf.fit(X_train, y_train)
    rsf_val = rsf.predict(X_val)
    rsf_tcga = rsf.predict(X_tcga)
    
    # 2. Train Tuned DeepSurv
    ds = train_deepsurv(X_train, y_train, seed, best_params)
    ds_val = predict_deepsurv(ds, X_val)
    ds_tcga = predict_deepsurv(ds, X_tcga)
    
    c_ds_tcga = concordance_index_censored(y_tcga['event'], y_tcga['time'], ds_tcga)[0]
    results['Tuned DeepSurv'].append(c_ds_tcga)
    
    # --- Ensemble B: Rank Normalization ---
    rank_rsf_val = rankdata(rsf_val) / len(rsf_val)
    rank_ds_val = rankdata(ds_val) / len(ds_val)
    
    best_b, best_alpha_b = -1, 0
    for alpha in np.linspace(0, 1, 11):
        ens_val = alpha * rank_rsf_val + (1 - alpha) * rank_ds_val
        c_val = concordance_index_censored(y_val['event'], y_val['time'], ens_val)[0]
        if c_val > best_b: best_b, best_alpha_b = c_val, alpha
        
    rank_rsf_tcga = apply_rank(rsf_val, rsf_tcga)
    rank_ds_tcga = apply_rank(ds_val, ds_tcga)
    ens_b_tcga = best_alpha_b * rank_rsf_tcga + (1 - best_alpha_b) * rank_ds_tcga
    
    c_tcga_ens = concordance_index_censored(y_tcga['event'], y_tcga['time'], ens_b_tcga)[0]
    results['Ensemble B (Rank)'].append(c_tcga_ens)
    print(f"Seed {seed} -> Tuned DeepSurv: {c_ds_tcga:.4f} | Ensemble B: {c_tcga_ens:.4f}")

print("\n=== Final External Validation (TCGA) ===")
for name, res in results.items():
    print(f"{name}: {np.mean(res):.4f} ± {np.std(res):.4f}")
