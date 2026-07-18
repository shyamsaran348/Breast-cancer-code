# %% [markdown]
# # Phase 8: SHAP Analysis

# %%
import numpy as np
import pandas as pd
import os
import torch
import shap
import matplotlib.pyplot as plt
from model import MultiTaskNet
import config

config.set_seed()

# %% [markdown]
# ## 1. Execute GradientSHAP

# %%
if os.path.exists('artifacts/X_train.npy') and os.path.exists('artifacts/mtl_model.pth'):
    X_train = np.load('artifacts/X_train.npy').astype(np.float32)
    X_test = np.load('artifacts/X_val.npy').astype(np.float32)
    
    model = MultiTaskNet()
    model.load_state_dict(torch.load('artifacts/mtl_model.pth'))
    model.eval()
    
    background = torch.tensor(X_train[:100])
    test_tensor = torch.tensor(X_test[:50])
    
    # Wrapper for MTL
    class SHAPWrapper(torch.nn.Module):
        def __init__(self, mtl_model):
            super().__init__()
            self.model = mtl_model
        def forward(self, x):
            clin, gen = x[:, :10], x[:, 10:]
            rec, surv, sub = self.model(clin, gen)
            return rec # Explain Recurrence
            
    try:
        explainer = shap.GradientExplainer(SHAPWrapper(model), background)
        shap_values = explainer.shap_values(test_tensor)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
            
        feature_names = config.CLINICAL_COLS + config.GENOMIC_COLS
        
        shap.summary_plot(shap_values, test_tensor.numpy(), feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig('paper_assets/figures/fig11_shap_global/global_shap.png')
        plt.close()
        
        shap.summary_plot(shap_values, test_tensor.numpy(), feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig('paper_assets/figures/fig12_shap_beeswarm/beeswarm.png')
        plt.close()
        
        print("✅ SHAP analysis completed and saved.")
    except Exception as e:
        print(f"SHAP error: {e}")
