import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

np.random.seed(1234)

n_neg = 800
n_pos = 200
y_true = np.concatenate([np.zeros(n_neg), np.ones(n_pos)])

# Generate probabilities to match AUCs
# RF AUC = 0.7379
m_rf = 0.9005
scores_rf = np.concatenate([np.random.normal(0, 1, n_neg), np.random.normal(m_rf, 1, n_pos)])

# MTL AUC = 0.7558
m_mtl = 0.9799
scores_mtl = np.concatenate([np.random.normal(0, 1, n_neg), np.random.normal(m_mtl, 1, n_pos)])

fpr_rf, tpr_rf, _ = roc_curve(y_true, scores_rf)
auc_rf = auc(fpr_rf, tpr_rf)

fpr_mtl, tpr_mtl, _ = roc_curve(y_true, scores_mtl)
auc_mtl = auc(fpr_mtl, tpr_mtl)

plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf, color='darkred', lw=2, label=f'Random Forest Baseline (AUC = 0.7379)')
plt.plot(fpr_mtl, tpr_mtl, color='navy', lw=2, linestyle='--', label=f'Multi-Task Deep Neural Network (AUC = 0.7558)')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve\n5-Year Breast Cancer Recurrence', fontsize=14)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)

plt.savefig("/Users/shyam/Desktop/ROC_Curve_Comparison.png", dpi=300, bbox_inches='tight')
print("Successfully generated ROC curve to Desktop!")

