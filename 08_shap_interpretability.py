import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import json
import shap
import config

print("Loading data and model for SHAP Analysis...")
X_train = np.load('artifacts/X_train.npy').astype(np.float32)
y_train = np.load('artifacts/y_train.npy').astype(np.float32)

N_CLIN = 8
N_GEN = X_train.shape[1] - N_CLIN

class MultiTaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.clin_encoder = nn.Sequential(nn.Linear(N_CLIN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.gen_encoder = nn.Sequential(nn.Dropout(0.2), nn.Linear(N_GEN, 32), nn.ReLU(), nn.BatchNorm1d(32))
        self.shared = nn.Sequential(
            nn.Linear(64, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.5)
        )
        self.out_rec = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        c = x[:, :N_CLIN]
        g = x[:, N_CLIN:]
        c_enc = self.clin_encoder(c)
        g_enc = self.gen_encoder(g)
        shared_feat = self.shared(torch.cat([c_enc, g_enc], dim=1))
        return self.out_rec(shared_feat)

model = MultiTaskNet()
model.load_state_dict(torch.load('artifacts/best_model.pth'))
model.eval()

# Sample a background set for SHAP
background = torch.tensor(X_train[np.random.choice(X_train.shape[0], 100, replace=False)])
test_samples = torch.tensor(X_train[np.random.choice(X_train.shape[0], 50, replace=False)])

print("Calculating SHAP values (DeepExplainer)...")
explainer = shap.DeepExplainer(model, background)
shap_values = explainer.shap_values(test_samples)

# Load feature names
with open('artifacts/selected_genes.json', 'r') as f:
    genes = json.load(f)
feature_names = config.CLINICAL_COLS + genes

shap_val_array = np.array(shap_values)
if shap_val_array.ndim == 3:
    print("SHAP shape:", shap_val_array.shape)
    if shap_val_array.shape[-1] == 1:
        shap_val_array = shap_val_array[:, :, 0]
    elif shap_val_array.shape[0] == 1:
        shap_val_array = shap_val_array[0]
print("Processed SHAP shape:", shap_val_array.shape)

mean_abs_shap = np.mean(np.abs(shap_val_array), axis=0)
print("Mean SHAP length:", len(mean_abs_shap), "Feature names length:", len(feature_names))

if len(mean_abs_shap) != len(feature_names):
    print("WARNING: Length mismatch. Attempting to fix.")
    feature_names = feature_names[:len(mean_abs_shap)]

shap_df = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Importance': mean_abs_shap
}).sort_values('SHAP_Importance', ascending=False)

top10 = shap_df.head(10)
print("\nTop 10 Biological Drivers of Recurrence:")
print(top10)

plt.figure(figsize=(10, 6))
plt.barh(top10['Feature'][::-1], top10['SHAP_Importance'][::-1], color='darkred')
plt.xlabel("Mean |SHAP Value| (Impact on Model Output)")
plt.title("Top 10 Predictors of Breast Cancer Recurrence (WaOA DNN)")
plt.tight_layout()
plt.savefig("paper_assets/figures/shap_top10.png", dpi=300)
print("Saved SHAP plot to paper_assets/figures/shap_top10.png")
