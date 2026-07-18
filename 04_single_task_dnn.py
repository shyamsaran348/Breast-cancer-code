# %% [markdown]
# # Phase 4: Single Task DNN Baselines

# %%
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from pycox.models import CoxPH
import torchtuples as tt
from pycox.evaluation import EvalSurv
import config

config.set_seed()

# %% [markdown]
# ## 1. Load Data

# %%
try:
    X_train = np.load('artifacts/X_train.npy').astype(np.float32)
    X_val = np.load('artifacts/X_val.npy').astype(np.float32)
    y_train = np.load('artifacts/y_train.npy')
    y_val = np.load('artifacts/y_val.npy')
    
    y_train_rec = y_train[:, 0].astype(np.float32)
    y_val_rec = y_val[:, 0].astype(np.float32)
    y_train_time = y_train[:, 1].astype(np.float32)
    y_train_event = y_train[:, 2].astype(np.float32)
    y_val_time = y_val[:, 1].astype(np.float32)
    y_val_event = y_val[:, 2].astype(np.float32)
    
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train_rec))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val_rec))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
except:
    X_train = None

# %% [markdown]
# ## 2. Train Single-Task Recurrence (PyTorch)

# %%
if X_train is not None:
    rec_model = nn.Sequential(
        nn.Linear(X_train.shape[1], 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
        nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(32, 1)
    )
    opt = optim.Adam(rec_model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    
    for epoch in range(50):
        rec_model.train()
        for x_b, y_b in train_loader:
            opt.zero_grad()
            loss = loss_fn(rec_model(x_b).squeeze(), y_b)
            loss.backward()
            opt.step()
            
    rec_model.eval()
    with torch.no_grad():
        preds = torch.sigmoid(rec_model(torch.tensor(X_val))).squeeze().numpy()
        auc_rec = roc_auc_score(y_val_rec, preds)
        
    df_base = pd.read_csv('paper_assets/tables/table4_baselines/table4_baselines.csv', index_col=0) if os.path.exists('paper_assets/tables/table4_baselines/table4_baselines.csv') else pd.DataFrame()
    df_base.loc['Single-Task DNN', ('Recurrence', 'AUC')] = auc_rec

    print("\nTraining Single-Task Survival DNN (DeepSurv)...")
    get_target = lambda df_time, df_event: (df_time, df_event)
    y_train_surv = get_target(y_train_time, y_train_event)
    y_val_surv = get_target(y_val_time, y_val_event)
    
    net_surv = nn.Sequential(
        nn.Linear(X_train.shape[1], 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.3),
        nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1)
    )
    
    model_surv = CoxPH(net_surv, tt.optim.Adam)
    model_surv.fit(X_train, y_train_surv, batch_size=32, epochs=50, callbacks=[tt.callbacks.EarlyStopping()], val_data=(X_val, y_val_surv), verbose=False)
    
    _ = model_surv.compute_baseline_hazards()
    surv_df = model_surv.predict_surv_df(X_val)
    
    ev = EvalSurv(surv_df, y_val_time, y_val_event, censor_surv='km')
    c_index_surv = ev.concordance_td()
    
    df_base.loc['Single-Task DNN', ('Survival', 'C-index')] = c_index_surv
    df_base.to_csv('paper_assets/tables/table4_baselines/table4_baselines.csv')
    print("✅ Appended Single-Task DNN metrics to Table 4.")
