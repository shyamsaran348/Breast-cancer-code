import numpy as np
import pandas as pd
from sksurv.metrics import integrated_brier_score, brier_score
from sksurv.ensemble import RandomSurvivalForest
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")

print("Loading Data for Calibration...")
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/survival_data/y_train.npy')
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

print("Training RSF...")
rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, max_features='sqrt', n_jobs=-1, random_state=42)
rsf.fit(X_train, y_train)

times = np.percentile(y_tcga['time'][y_tcga['event']], np.linspace(5, 95, 20))
surv_funcs = rsf.predict_survival_function(X_tcga)
preds = np.asarray([[fn(t) for t in times] for fn in surv_funcs])

ibs = integrated_brier_score(y_train, y_tcga, preds, times)
print(f"\n--- CALIBRATION METRICS ---")
print(f"RSF TCGA Integrated Brier Score (IBS): {ibs:.4f}  (Lower is better, <0.25 is predictive)")

t, score = brier_score(y_train, y_tcga, preds, times)

plt.figure(figsize=(10, 6))
plt.plot(t, score, marker='o', label=f'RSF (IBS={ibs:.3f})')
plt.axhline(0.25, linestyle='--', color='red', label="Random Guessing (0.25)")
plt.title("Time-dependent Brier Score (RSF on TCGA)")
plt.xlabel("Time (Months)")
plt.ylabel("Brier Score")
plt.ylim(0, 0.3)
plt.legend()
plt.savefig("artifacts/brier_score.png")
print("Saved Brier score plot to artifacts/brier_score.png")
