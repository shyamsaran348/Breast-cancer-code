import numpy as np
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest
import config

print("Loading Harmonized Survival Data...")
X_train = np.load('artifacts/survival_data/X_train.npy')
X_val = np.load('artifacts/survival_data/X_val.npy')
X_tcga = np.load('artifacts/survival_data/X_tcga.npy')

y_train = np.load('artifacts/survival_data/y_train.npy')
y_val = np.load('artifacts/survival_data/y_val.npy')
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

N_CLIN = len(config.CLINICAL_COLS)

print("\n==============================================")
print("--- CLINICAL ONLY BENCHMARK ---")
print("==============================================")
X_train_c = X_train[:, :N_CLIN]
X_val_c = X_val[:, :N_CLIN]
X_tcga_c = X_tcga[:, :N_CLIN]

# CoxPH Clinical
cox_clin = CoxPHSurvivalAnalysis(alpha=1e-4) # Small L2 penalty for stability
cox_clin.fit(X_train_c, y_train)
print(f"CoxPH (Clinical) - METABRIC Val C-Index: {cox_clin.score(X_val_c, y_val):.4f}")
print(f"CoxPH (Clinical) - TCGA Val C-Index: {cox_clin.score(X_tcga_c, y_tcga):.4f}")

# RSF Clinical
rsf_clin = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, n_jobs=-1, random_state=42)
rsf_clin.fit(X_train_c, y_train)
print(f"RSF (Clinical)   - METABRIC Val C-Index: {rsf_clin.score(X_val_c, y_val):.4f}")
print(f"RSF (Clinical)   - TCGA Val C-Index: {rsf_clin.score(X_tcga_c, y_tcga):.4f}")


print("\n==============================================")
print("--- CLINICAL + GENOMICS BENCHMARK ---")
print("==============================================")

# Elastic Net Cox
# We use elastic net instead of basic CoxPH to prevent overfitting with genomic cols
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

enet = CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01)
enet.fit(X_train, y_train)
print(f"Elastic-Net Cox (Full) - METABRIC Val C-Index: {enet.score(X_val, y_val):.4f}")
print(f"Elastic-Net Cox (Full) - TCGA Val C-Index: {enet.score(X_tcga, y_tcga):.4f}")

# RSF Full
rsf_full = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, max_features='sqrt', n_jobs=-1, random_state=42)
rsf_full.fit(X_train, y_train)
print(f"RSF (Full)             - METABRIC Val C-Index: {rsf_full.score(X_val, y_val):.4f}")
print(f"RSF (Full)             - TCGA Val C-Index: {rsf_full.score(X_tcga, y_tcga):.4f}")

# XGBoost Survival
import xgboost as xgb
from sksurv.metrics import concordance_index_censored

def run_xgb_surv(X_tr, y_tr, X_val_set, y_val_set, X_test_set, y_test_set):
    # XGBoost expects censored time to be negative
    y_tr_xgb = np.where(y_tr['event'], y_tr['time'], -y_tr['time'])
    
    dtrain = xgb.DMatrix(X_tr, label=y_tr_xgb)
    dval = xgb.DMatrix(X_val_set)
    dtest = xgb.DMatrix(X_test_set)
    
    params = {
        'objective': 'survival:cox',
        'learning_rate': 0.05,
        'max_depth': 3,
        'subsample': 0.8,
        'seed': 42
    }
    bst = xgb.train(params, dtrain, num_boost_round=100)
    
    preds_val = bst.predict(dval)
    preds_test = bst.predict(dtest)
    
    c_val = concordance_index_censored(y_val_set['event'], y_val_set['time'], preds_val)[0]
    c_test = concordance_index_censored(y_test_set['event'], y_test_set['time'], preds_test)[0]
    return c_val, c_test

c_val_xgb_c, c_test_xgb_c = run_xgb_surv(X_train_c, y_train, X_val_c, y_val, X_tcga_c, y_tcga)
print(f"XGBoost (Clinical)     - METABRIC Val C-Index: {c_val_xgb_c:.4f}")
print(f"XGBoost (Clinical)     - TCGA Val C-Index: {c_test_xgb_c:.4f}")

c_val_xgb_f, c_test_xgb_f = run_xgb_surv(X_train, y_train, X_val, y_val, X_tcga, y_tcga)
print(f"XGBoost (Full)         - METABRIC Val C-Index: {c_val_xgb_f:.4f}")
print(f"XGBoost (Full)         - TCGA Val C-Index: {c_test_xgb_f:.4f}")
