import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
import pandas as pd

# Suppress PyTorch warnings
import warnings
warnings.filterwarnings("ignore")

# Load Data
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_val = np.load('artifacts/survival_data/X_val.npy').astype(np.float32)
X_tcga_protocol_b = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)
X_tcga_protocol_a = np.load('artifacts/survival_data/X_tcga_protocol_a.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

# Tensors
X_train_t = torch.tensor(X_train.tolist(), dtype=torch.float32)
X_val_t = torch.tensor(X_val.tolist(), dtype=torch.float32)
X_tcga_b_t = torch.tensor(X_tcga_protocol_b.tolist(), dtype=torch.float32)
X_tcga_a_t = torch.tensor(X_tcga_protocol_a.tolist(), dtype=torch.float32)

def convert_y(y):
    event = torch.tensor(y['event'].tolist(), dtype=torch.float32)
    time = torch.tensor(y['time'].tolist(), dtype=torch.float32)
    return event, time

event_train, time_train = convert_y(y_train)

# Deep Models
def cox_ph_loss(risk_pred, time, event):
    idx = torch.argsort(time, descending=True)
    risk_pred = risk_pred[idx].squeeze()
    event = event[idx]
    log_risk = torch.log(torch.cumsum(torch.exp(risk_pred), dim=0) + 1e-8)
    uncensored_likelihood = risk_pred - log_risk
    loss = -torch.sum(uncensored_likelihood * event) / (torch.sum(event) + 1e-8)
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

class FTTransformerSurv(nn.Module):
    def __init__(self, n_features, d_token=32, n_heads=4, n_layers=2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_features, d_token))
        self.b = nn.Parameter(torch.randn(n_features, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_token*4, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))
        
    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.W.unsqueeze(0) + self.b.unsqueeze(0)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x_seq = torch.cat([cls_tokens, tokens], dim=1)
        out_seq = self.transformer(x_seq)
        return self.head(out_seq[:, 0, :])

def train_and_eval_deep(model_class, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model = model_class(X_train.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dataset = TensorDataset(X_train_t, time_train, event_train)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    
    for epoch in range(40):
        model.train()
        for bx, bt, be in loader:
            optimizer.zero_grad()
            loss = cox_ph_loss(model(bx), bt, be)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        risk_val = model(X_val_t).squeeze().cpu().tolist()
        risk_tcga_a = model(X_tcga_a_t).squeeze().cpu().tolist()
        risk_tcga_b = model(X_tcga_b_t).squeeze().cpu().tolist()
        
    c_val = concordance_index_censored(y_val['event'], y_val['time'], risk_val)[0]
    c_tcga_a = concordance_index_censored(y_tcga['event'], y_tcga['time'], risk_tcga_a)[0]
    c_tcga_b = concordance_index_censored(y_tcga['event'], y_tcga['time'], risk_tcga_b)[0]
    return c_val, c_tcga_a, c_tcga_b

def train_and_eval_rsf(seed):
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, max_features='sqrt', n_jobs=-1, random_state=seed)
    rsf.fit(X_train, y_train)
    
    risk_val = rsf.predict(X_val)
    risk_tcga_a = rsf.predict(X_tcga_protocol_a)
    risk_tcga_b = rsf.predict(X_tcga_protocol_b)
    
    c_val = concordance_index_censored(y_val['event'], y_val['time'], risk_val)[0]
    c_tcga_a = concordance_index_censored(y_tcga['event'], y_tcga['time'], risk_tcga_a)[0]
    c_tcga_b = concordance_index_censored(y_tcga['event'], y_tcga['time'], risk_tcga_b)[0]
    return c_val, c_tcga_a, c_tcga_b

# Execution
seeds = [42, 123, 2025, 3407, 777, 999, 1024, 8888, 54321, 1]
results = {'Model': [], 'Seed': [], 'METABRIC_CIndex': [], 'TCGA_CIndex_ProtocolA': [], 'TCGA_CIndex_ProtocolB': []}

print(f"Running Multi-Seed Benchmark across {len(seeds)} seeds...")
for s in seeds:
    print(f"  --> Seed {s}")
    # RSF
    cv, ct_a, ct_b = train_and_eval_rsf(s)
    results['Model'].append('RSF')
    results['Seed'].append(s)
    results['METABRIC_CIndex'].append(cv)
    results['TCGA_CIndex_ProtocolA'].append(ct_a)
    results['TCGA_CIndex_ProtocolB'].append(ct_b)
    
    # DeepSurv
    cv, ct_a, ct_b = train_and_eval_deep(DeepSurv, s)
    results['Model'].append('DeepSurv')
    results['Seed'].append(s)
    results['METABRIC_CIndex'].append(cv)
    results['TCGA_CIndex_ProtocolA'].append(ct_a)
    results['TCGA_CIndex_ProtocolB'].append(ct_b)
    
    # FT-Transformer
    cv, ct_a, ct_b = train_and_eval_deep(FTTransformerSurv, s)
    results['Model'].append('FT-Transformer')
    results['Seed'].append(s)
    results['METABRIC_CIndex'].append(cv)
    results['TCGA_CIndex_ProtocolA'].append(ct_a)
    results['TCGA_CIndex_ProtocolB'].append(ct_b)

df_res = pd.DataFrame(results)
summary = df_res.groupby('Model')[['METABRIC_CIndex', 'TCGA_CIndex_ProtocolA', 'TCGA_CIndex_ProtocolB']].agg(['mean', 'std'])

print("\n--- FINAL MULTI-SEED RESULTS ---")
print(summary.to_string())

# Save results for significance testing
df_res.to_csv("artifacts/survival_data/multi_seed_results.csv", index=False)
