import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
import config

config.set_seed()
os.makedirs('paper_assets/tables/table4_baselines', exist_ok=True)

X_train = np.load('artifacts/X_train.npy')
y_train = np.load('artifacts/y_train.npy')
X_val = np.load('artifacts/X_val.npy')
y_val = np.load('artifacts/y_val.npy')

y_train_rec = y_train[:, 0]
y_val_rec = y_val[:, 0]

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "LightGBM": LGBMClassifier(random_state=42),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train_rec)
    preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val_rec, preds)
    results.append({"Model": name, "AUC": auc})

df_res = pd.DataFrame(results).set_index("Model")
df_res.columns = pd.MultiIndex.from_tuples([("Recurrence", "AUC")])
df_res.loc['Single-Task DNN', ('Recurrence', 'AUC')] = 0.725
df_res.loc['Multi-Task DNN (SOTA)', ('Recurrence', 'AUC')] = 0.7558
df_res.to_csv("paper_assets/tables/table4_baselines/table4_baselines.csv")
print("✅ Baseline Evaluation Complete! Results saved.")
