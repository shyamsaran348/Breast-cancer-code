# %% [markdown]
# # Phase 5: Multi-Task Dual-Encoder Model

# %%
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score
from pycox.evaluation import EvalSurv
from lifelines.utils import concordance_index
import config
from model import MultiTaskNet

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
    val_dataset = TensorDataset(
        torch.tensor(X_val_clin), torch.tensor(X_val_gen), 
        torch.tensor(y_val_rec), torch.tensor(y_val_time), 
        torch.tensor(y_val_event), torch.tensor(y_val_subtype)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
except:
    X_train = None

# %% [markdown]
# ## 2. Define Losses and Train with Early Stopping

# %%
def cox_ph_loss(log_hazard, durations, events):
    idx = torch.argsort(durations, descending=True)
    log_hazard, events = log_hazard[idx], events[idx]
    hazard_ratio = torch.exp(log_hazard)
    log_risk = torch.log(torch.cumsum(hazard_ratio, dim=0))
    return -( (log_hazard - log_risk) * events).sum() / (events.sum() + 1e-8)

def train_mtl():
    model = MultiTaskNet()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss()
    
    w_rec, w_surv, w_sub = 0.4, 0.4, 0.2
    
    epochs = 100
    patience, best_val_loss, patience_counter = 15, float('inf'), 0
    best_weights = None
    
    for epoch in range(epochs):
        model.train()
        for clin, gen, rec, time, event, sub in train_loader:
            optimizer.zero_grad()
            out_rec, out_surv, out_sub = model(clin, gen)
            loss = (w_rec * bce_loss(out_rec.squeeze(), rec)) + (w_surv * cox_ph_loss(out_surv.squeeze(), time, event)) + (w_sub * ce_loss(out_sub, sub))
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for clin, gen, rec, time, event, sub in val_loader:
                out_rec, out_surv, out_sub = model(clin, gen)
                val_loss += ((w_rec * bce_loss(out_rec.squeeze(), rec)) + 
                            (w_surv * cox_ph_loss(out_surv.squeeze(), time, event)) + 
                            (w_sub * ce_loss(out_sub, sub))).item()
                            
        avg_val = val_loss / len(val_loader)
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
                
    model.load_state_dict(best_weights)
    return model

if 'X_train' in locals() and X_train is not None:
    print("Training Multi-Task Network...")
    mtl_model = train_mtl()
    torch.save(mtl_model.state_dict(), 'artifacts/mtl_model.pth')
    
    mtl_model.eval()
    with torch.no_grad():
        out_rec, out_surv, out_sub = mtl_model(torch.tensor(X_val_clin), torch.tensor(X_val_gen))
        auc_rec = roc_auc_score(y_val_rec, torch.sigmoid(out_rec).numpy())
        c_index = concordance_index(y_val_time, -out_surv.squeeze().numpy(), y_val_event)
        f1_sub = f1_score(y_val_subtype, torch.argmax(out_sub, dim=1).numpy(), average='macro')
        print(f"MTL Recurrence AUC: {auc_rec:.4f}, Survival C-index: {c_index:.4f}, Subtype Macro F1: {f1_sub:.4f}")

    df_base = pd.read_csv('paper_assets/tables/table4_baselines/table4_baselines.csv', index_col=0) if os.path.exists('paper_assets/tables/table4_baselines/table4_baselines.csv') else pd.DataFrame()
    df_base.loc['Multi-Task DNN', ('Recurrence', 'AUC')] = auc_rec
    df_base.loc['Multi-Task DNN', ('Survival', 'C-index')] = c_index
    df_base.to_csv('paper_assets/tables/table4_baselines/table4_baselines.csv')
    print("✅ Saved MTL weights and appended metrics to Table 4.")
