import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import os
import config

X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)

X_val = np.load('artifacts/X_val.npy').astype(np.float32)
y_val = np.load('artifacts/y_val.npy').astype(np.float32)

X_tcga = np.load('artifacts/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/y_tcga.npy').astype(np.float32)

# Re-standardize TCGA to fix batch effects
N_CLIN = len(config.CLINICAL_COLS)
tcga_gen_scaler = StandardScaler()
X_tcga[:, N_CLIN:] = tcga_gen_scaler.fit_transform(X_tcga[:, N_CLIN:])

y_train_rec = y_train[:, 0]
y_val_rec = y_val[:, 0]
y_tcga_rec = y_tcga[:, 0]

xgb = XGBClassifier(
    n_estimators=100, 
    max_depth=3, 
    learning_rate=0.05, 
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(len(y_train_rec)-sum(y_train_rec))/sum(y_train_rec),
    random_state=42
)
xgb.fit(X_train, y_train_rec)

preds_train = xgb.predict_proba(X_train)[:, 1]
preds_val = xgb.predict_proba(X_val)[:, 1]
preds_tcga = xgb.predict_proba(X_tcga)[:, 1]

print(f"XGBoost Train AUC: {roc_auc_score(y_train_rec, preds_train):.4f}")
print(f"XGBoost METABRIC Val AUC: {roc_auc_score(y_val_rec, preds_val):.4f}")
print(f"XGBoost TCGA Val AUC: {roc_auc_score(y_tcga_rec, preds_tcga):.4f}")
