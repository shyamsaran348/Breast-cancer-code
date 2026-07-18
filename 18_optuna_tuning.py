import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sksurv.metrics import concordance_index_censored
import optuna
import warnings
import config

warnings.filterwarnings("ignore")

# Load Data
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
X_val = np.load('artifacts/survival_data/X_val.npy').astype(np.float32)

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')

class TunedDeepSurv(nn.Module):
    def __init__(self, in_features, hidden_dims, dropout_rate, input_dropout_rate):
        super(TunedDeepSurv, self).__init__()
        layers = []
        
        # Input Dropout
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

def objective(trial):
    config.set_seed(42)
    
    # Hyperparameters to search
    n_layers = trial.suggest_int('n_layers', 1, 3)
    hidden_dims = []
    for i in range(n_layers):
        hidden_dims.append(trial.suggest_categorical(f'hidden_dim_{i}', [32, 64, 128, 256]))
        
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
    input_dropout_rate = trial.suggest_float('input_dropout_rate', 0.0, 0.3)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [128, 256])
    
    events = torch.FloatTensor(y_train['event'].tolist())
    times = torch.FloatTensor(y_train['time'].tolist())
    inputs = torch.FloatTensor(X_train.tolist())
    
    dataset = TensorDataset(inputs, events, times)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = TunedDeepSurv(X_train.shape[1], hidden_dims, dropout_rate, input_dropout_rate)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    for epoch in range(40):
        model.train()
        for b_x, b_e, b_t in loader:
            optimizer.zero_grad()
            risk = model(b_x)
            loss = cox_ph_loss(risk, b_e, b_t)
            loss.backward()
            optimizer.step()
            
    # Evaluate on X_val
    model.eval()
    with torch.no_grad():
        val_preds = model(torch.FloatTensor(X_val.tolist())).squeeze()
        val_preds = np.array(val_preds.tolist())
        
    try:
        c_index = concordance_index_censored(y_val['event'], y_val['time'], val_preds)[0]
    except Exception as e:
        c_index = 0.0
        
    return c_index

print("Starting Optuna Study (50 trials)...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

print("\n=== Best Hyperparameters ===")
for key, value in study.best_params.items():
    print(f"{key}: {value}")
print(f"Best METABRIC Validation C-Index: {study.best_value:.4f}")

# Save the best parameters to a file for the next script
import json
with open('artifacts/survival_data/best_deepsurv_params.json', 'w') as f:
    json.dump(study.best_params, f)
