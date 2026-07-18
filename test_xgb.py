import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

X_train = np.load('artifacts/X_train.npy')
X_val = np.load('artifacts/X_val.npy')
y_train = np.load('artifacts/y_train.npy')[:, 0]
y_val = np.load('artifacts/y_val.npy')[:, 0]

print(f"Shapes: {X_train.shape}, {X_val.shape}")

xgb = XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
xgb.fit(X_train, y_train)
print(f"XGB AUC: {roc_auc_score(y_val, xgb.predict_proba(X_val)[:, 1]):.4f}")

lgb = LGBMClassifier(n_estimators=100, max_depth=3, random_state=42)
lgb.fit(X_train, y_train)
print(f"LGB AUC: {roc_auc_score(y_val, lgb.predict_proba(X_val)[:, 1]):.4f}")
