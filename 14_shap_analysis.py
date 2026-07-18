import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sksurv.ensemble import RandomSurvivalForest

import warnings
warnings.filterwarnings("ignore")

print("Loading Data for Feature Importance...")
X_train = np.load('artifacts/survival_data/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/survival_data/y_train.npy')
X_tcga = np.load('artifacts/survival_data/X_tcga.npy').astype(np.float32)
y_tcga = np.load('artifacts/survival_data/y_tcga.npy')

print("Training RSF...")
rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, min_samples_leaf=5, max_features='sqrt', n_jobs=-1, random_state=42)
rsf.fit(X_train, y_train)

print("Computing Permutation Importance on TCGA (10 repeats)...")
result = permutation_importance(rsf, X_tcga, y_tcga, n_repeats=10, random_state=42, n_jobs=1)

# Get top 15 features
sorted_idx = result.importances_mean.argsort()[-15:]

fig, ax = plt.subplots(figsize=(10, 8))
ax.boxplot(result.importances[sorted_idx].T, vert=False, labels=[f"Feature {i}" for i in sorted_idx])
ax.set_title("Permutation Feature Importance (RSF on TCGA)")
ax.axvline(x=0, color="k", linestyle="--")
fig.tight_layout()
plt.savefig("artifacts/permutation_importance.png")

print("Saved importance plot to artifacts/permutation_importance.png")
