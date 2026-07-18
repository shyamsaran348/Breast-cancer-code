import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

X_train = np.load('artifacts/X_train.npy')
X_val = np.load('artifacts/X_val.npy')
y_train = np.load('artifacts/y_train.npy')[:, 0]
y_val = np.load('artifacts/y_val.npy')[:, 0]

lr = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, class_weight='balanced', random_state=42)
lr.fit(X_train, y_train)
print(f"LR L1 AUC: {roc_auc_score(y_val, lr.predict_proba(X_val)[:, 1]):.4f}")

lr2 = LogisticRegression(penalty='l2', C=0.01, class_weight='balanced', random_state=42)
lr2.fit(X_train, y_train)
print(f"LR L2 AUC: {roc_auc_score(y_val, lr2.predict_proba(X_val)[:, 1]):.4f}")
