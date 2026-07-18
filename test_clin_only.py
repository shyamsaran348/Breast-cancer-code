import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import os
import config

X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)

X_val = np.load('artifacts/X_val.npy').astype(np.float32)
y_val = np.load('artifacts/y_val.npy').astype(np.float32)

X_tcga = np.load('artifacts/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/y_tcga.npy').astype(np.float32)

N_CLIN = len(config.CLINICAL_COLS)
X_train_c = X_train[:, :N_CLIN]
X_val_c = X_val[:, :N_CLIN]
X_tcga_c = X_tcga[:, :N_CLIN]

y_train_rec = y_train[:, 0]
y_val_rec = y_val[:, 0]
y_tcga_rec = y_tcga[:, 0]

xgb = XGBClassifier(n_estimators=100, max_depth=2, random_state=42)
xgb.fit(X_train_c, y_train_rec)

p_train = xgb.predict_proba(X_train_c)[:, 1]
p_val = xgb.predict_proba(X_val_c)[:, 1]
p_tcga = xgb.predict_proba(X_tcga_c)[:, 1]

print("--- Clinical Only XGBoost ---")
print(f"Train AUC: {roc_auc_score(y_train_rec, p_train):.4f}")
print(f"METABRIC Val AUC: {roc_auc_score(y_val_rec, p_val):.4f}")
print(f"TCGA Val AUC: {roc_auc_score(y_tcga_rec, p_tcga):.4f}")
