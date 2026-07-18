# %% [markdown]
# # Phase 6: Ablation Study

# %%
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score
from lifelines.utils import concordance_index
from model import MultiTaskNet
import config

config.set_seed()

# %% [markdown]
# ## 1. Load Data

# %%
try:
    X_train = np.load('artifacts/X_train.npy').astype(np.float32)
    X_val = np.load('artifacts/X_val.npy').astype(np.float32)
    y_train = np.load('artifacts/y_train.npy').astype(np.float32)
    y_val = np.load('artifacts/y_val.npy').astype(np.float32)
    
    X_train_clin, X_train_gen = X_train[:, :len(config.CLINICAL_COLS)], X_train[:, len(config.CLINICAL_COLS):]
    X_val_clin, X_val_gen = X_val[:, :len(config.CLINICAL_COLS)], X_val[:, len(config.CLINICAL_COLS):]
    
    y_train_rec, y_train_time, y_train_event, y_train_subtype = y_train[:, 0], y_train[:, 1], y_train[:, 2], y_train[:, 3].astype(np.int64)
    y_val_rec, y_val_time, y_val_event, y_val_subtype = y_val[:, 0], y_val[:, 1], y_val[:, 2], y_val[:, 3].astype(np.int64)
    
    train_dataset = TensorDataset(
        torch.tensor(X_train_clin), torch.tensor(X_train_gen), 
        torch.tensor(y_train_rec), torch.tensor(y_train_time), 
        torch.tensor(y_train_event), torch.tensor(y_train_subtype)
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
except:
    pass

# %% [markdown]
# ## 2. Ablation Logic

# %%
def cox_ph_loss(log_hazard, durations, events):
    idx = torch.argsort(durations, descending=True)
    events = events[idx]
    hazard_ratio = torch.exp(log_hazard[idx])
    log_risk = torch.log(torch.cumsum(hazard_ratio, dim=0))
    return -( (log_hazard[idx] - log_risk) * events).sum() / (events.sum() + 1e-8)

configs = {
    'Config A': [0.4, 0.4, 0.2],
    'Config B': [0.33, 0.33, 0.33],
    'Config C': [0.5, 0.3, 0.2],
    'Config D': [0.3, 0.5, 0.2],
    'Config E': [0.45, 0.45, 0.1]
}

results = []

if 'X_train' in locals() and X_train is not None:
    print("Running Ablation Study on Loss Weights...")
    for name, weights in configs.items():
        w_rec, w_surv, w_sub = weights
        model = MultiTaskNet()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
        
        # Train for 30 epochs
        for epoch in range(30):
            model.train()
            for clin, gen, rec, time, event, sub in train_loader:
                optimizer.zero_grad()
                o_rec, o_surv, o_sub = model(clin, gen)
                loss = (w_rec * bce(o_rec.squeeze(), rec) + 
                        w_surv * cox_ph_loss(o_surv.squeeze(), time, event) + 
                        w_sub * ce(o_sub, sub))
                loss.backward()
                optimizer.step()
                
        model.eval()
        with torch.no_grad():
            o_rec, o_surv, o_sub = model(torch.tensor(X_val_clin), torch.tensor(X_val_gen))
            auc = roc_auc_score(y_val_rec, torch.sigmoid(o_rec).numpy())
            c_index = concordance_index(y_val_time, -o_surv.squeeze().numpy(), y_val_event)
            f1 = f1_score(y_val_subtype, torch.argmax(o_sub, dim=1).numpy(), average='macro')
            
        results.append({'Configuration': name, 'w_Rec': w_rec, 'w_Surv': w_surv, 'w_Sub': w_sub, 'AUC': auc, 'C-index': c_index, 'Macro_F1': f1})
        print(f"{name}: AUC={auc:.4f}, C-index={c_index:.4f}, F1={f1:.4f}")

    df_ablation = pd.DataFrame(results)
    df_ablation.to_csv("paper_assets/tables/table5_ablation/table5_loss_weights.csv", index=False)
    print("✅ Ablation study complete.")
