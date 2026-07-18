import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from mealpy.swarm_based.WaOA import OriginalWaOA
from mealpy import FloatVar, IntegerVar
import config

config.set_seed()

# Load Data
X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)
X_val = np.load('artifacts/X_val.npy').astype(np.float32)
y_val = np.load('artifacts/y_val.npy').astype(np.float32)

N_CLIN = 8

X_train_clin = torch.tensor(X_train[:, :N_CLIN])
X_train_gen = torch.tensor(X_train[:, N_CLIN:])
N_GEN = X_train_gen.shape[1]
y_train_rec = torch.tensor(y_train[:, 0].reshape(-1, 1))

X_val_clin = torch.tensor(X_val[:, :N_CLIN])
X_val_gen = torch.tensor(X_val[:, N_CLIN:])
y_val_rec = y_val[:, 0]

train_dataset = TensorDataset(X_train_clin, X_train_gen, y_train_rec)

class TunableMultiTaskNet(nn.Module):
    def __init__(self, dropout_rate, hidden_dim_1, hidden_dim_2):
        super().__init__()
        self.clin_encoder = nn.Sequential(nn.Linear(N_CLIN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.gen_encoder = nn.Sequential(nn.Linear(N_GEN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        
        self.shared = nn.Sequential(
            nn.Linear(64, hidden_dim_1), nn.ReLU(), nn.BatchNorm1d(hidden_dim_1), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim_1, hidden_dim_2), nn.ReLU(), nn.Dropout(dropout_rate)
        )
        
        self.head_rec = nn.Sequential(
            nn.Linear(hidden_dim_2, 32), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(32, 1)
        )

    def forward(self, x_clin, x_gen):
        e_clin = self.clin_encoder(x_clin)
        e_gen = self.gen_encoder(x_gen)
        shared_rep = self.shared(torch.cat([e_clin, e_gen], dim=1))
        return self.head_rec(shared_rep)

def fitness_function(solution):
    lr = solution[0]
    dropout = solution[1]
    h1 = int(solution[2])
    h2 = int(solution[3])
    
    model = TunableMultiTaskNet(dropout_rate=dropout, hidden_dim_1=h1, hidden_dim_2=h2)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Fast training: 8 epochs
    for epoch in range(8):
        model.train()
        for b_clin, b_gen, b_rec in loader:
            optimizer.zero_grad()
            out_rec = model(b_clin, b_gen)
            loss = criterion(out_rec, b_rec)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        out_val = model(X_val_clin, X_val_gen)
        preds = torch.sigmoid(out_val).numpy().flatten()
        try:
            auc = roc_auc_score(y_val_rec, preds)
        except ValueError:
            auc = 0.5
            
    return 1.0 - auc

problem_dict = {
    "bounds": [
        FloatVar(lb=0.0001, ub=0.01, name="learning_rate"),
        FloatVar(lb=0.1, ub=0.5, name="dropout_rate"),
        IntegerVar(lb=64, ub=256, name="hidden_dim_1"),
        IntegerVar(lb=32, ub=128, name="hidden_dim_2")
    ],
    "minmax": "min",
    "obj_func": fitness_function
}

print("Running WaOA for PyTorch Multi-Task DNN Tuning...")
optimizer = OriginalWaOA(epoch=8, pop_size=10) # Smaller population/epoch due to DNN training time
g_best = optimizer.solve(problem_dict)

best_auc = 1.0 - g_best.target.fitness
print(f"✅ DNN Optimization Complete!")
print(f"Best Validation AUC: {best_auc:.4f}")
print(f"Best Parameters: {g_best.solution}")

table_path = "paper_assets/tables/table4_baselines/table4_baselines.csv"
if os.path.exists(table_path):
    df_res = pd.read_csv(table_path, index_col=0, header=[0, 1])
    df_res.loc['WaOA-Optimized DNN', ('Recurrence', 'AUC')] = round(best_auc, 4)
    df_res.to_csv(table_path)

# Convergence Plot
history = optimizer.history.list_global_best_fit
auc_history = [1.0 - x for x in history]

plt.figure(figsize=(8, 6))
plt.plot(range(1, len(auc_history) + 1), auc_history, marker='o', linestyle='-', color='#FF4500', linewidth=2)
plt.title('Walrus Optimization Algorithm Convergence (PyTorch DNN)', fontsize=14, fontweight='bold')
plt.xlabel('Iteration (Epoch)', fontsize=12)
plt.ylabel('Validation AUC', fontsize=12)
plt.grid(True, alpha=0.3)
os.makedirs('paper_assets/figures/fig16_metaheuristic', exist_ok=True)
plt.savefig('paper_assets/figures/fig16_metaheuristic/waoa_dnn_convergence.png', dpi=300, bbox_inches='tight')
print("✅ Convergence Plot saved to paper_assets/figures/fig16_metaheuristic/waoa_dnn_convergence.png")
