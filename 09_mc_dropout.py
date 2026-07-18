# %% [markdown]
# # Phase 9: Uncertainty Quantification (MC Dropout)

# %%
import numpy as np
import pandas as pd
import os
import torch
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from model import MultiTaskNet
import config

config.set_seed()

# %% [markdown]
# ## 1. MC Dropout Inference

# %%
def mc_predict(model, x_clin, x_gen, n_samples=100):
    model.train() # KEEP DROPOUT ACTIVE
    predictions = []
    with torch.no_grad():
        for _ in range(n_samples):
            out_rec, _, _ = model(x_clin, x_gen)
            preds = torch.sigmoid(out_rec).numpy()
            predictions.append(preds)
            
    pred_array = np.stack(predictions, axis=0)
    mean_pred = pred_array.mean(axis=0)
    ci_lower = np.percentile(pred_array, 2.5, axis=0)
    ci_upper = np.percentile(pred_array, 97.5, axis=0)
    return mean_pred, ci_lower, ci_upper

if os.path.exists('artifacts/X_val.npy') and os.path.exists('artifacts/mtl_model.pth'):
    X_val = np.load('artifacts/X_val.npy').astype(np.float32)
    y_val = np.load('artifacts/y_val.npy').astype(np.float32)
    
    X_val_clin, X_val_gen = X_val[:, :len(config.CLINICAL_COLS)], X_val[:, len(config.CLINICAL_COLS):]
    y_val_rec = y_val[:, 0]
    
    model = MultiTaskNet()
    model.load_state_dict(torch.load('artifacts/mtl_model.pth'))
    
    print("Running MC Dropout inference...")
    mean_pred, ci_lower, ci_upper = mc_predict(model, torch.tensor(X_val_clin), torch.tensor(X_val_gen), n_samples=100)
    
    # Save CI dataframe for plotting later
    df_ci = pd.DataFrame({'Mean_Risk': mean_pred.squeeze(), 'CI_Lower': ci_lower.squeeze(), 'CI_Upper': ci_upper.squeeze()})
    df_ci.to_csv('paper_assets/figures/fig14_mc_dropout/mc_dropout_ci.csv', index=False)
    
    # Calibration Curve
    print("Plotting Calibration Curve...")
    prob_true, prob_pred = calibration_curve(y_val_rec, mean_pred, n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o')
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel('Mean Predicted Risk')
    plt.ylabel('True Fraction of Positives')
    plt.title('Calibration Curve')
    plt.savefig('paper_assets/figures/fig9_calibration/calibration.png')
    plt.close()
    
    print("✅ Calibration and MC Dropout completed.")
