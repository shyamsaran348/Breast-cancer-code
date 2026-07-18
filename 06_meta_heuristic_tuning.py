import numpy as np
import pandas as pd
import os
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from mealpy.swarm_based.WaOA import OriginalWaOA
from mealpy import FloatVar, IntegerVar
import config
import matplotlib.pyplot as plt

# Load Data
X_train = np.load('artifacts/X_train.npy')
y_train = np.load('artifacts/y_train.npy')
X_val = np.load('artifacts/X_val.npy')
y_val = np.load('artifacts/y_val.npy')

y_train_rec = y_train[:, 0]
y_val_rec = y_val[:, 0]

# Define Fitness Function
def fitness_function(solution):
    lr = solution[0]
    n_est = int(solution[1])
    depth = int(solution[2])
    leaves = int(solution[3])
    min_child = int(solution[4])
    
    model = LGBMClassifier(
        learning_rate=lr,
        n_estimators=n_est,
        max_depth=depth,
        num_leaves=leaves,
        min_child_samples=min_child,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train_rec)
    preds = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val_rec, preds)
    
    # We want to MAXIMIZE AUC, so we MINIMIZE (1 - AUC)
    return 1.0 - auc

# Define Problem
problem_dict = {
    "bounds": [
        FloatVar(lb=0.001, ub=0.3, name="learning_rate"),
        IntegerVar(lb=50, ub=300, name="n_estimators"),
        IntegerVar(lb=3, ub=15, name="max_depth"),
        IntegerVar(lb=10, ub=100, name="num_leaves"),
        IntegerVar(lb=10, ub=100, name="min_child_samples")
    ],
    "minmax": "min",
    "obj_func": fitness_function
}

print("Running Walrus Optimization Algorithm (WaOA) for Hyperparameter Tuning...")
# Initialize Optimizer (Epochs=15, Population=20)
optimizer = OriginalWaOA(epoch=15, pop_size=20)

# Run Optimization
g_best = optimizer.solve(problem_dict)

best_auc = 1.0 - g_best.target.fitness
print(f"✅ Optimization Complete!")
print(f"Best Validation AUC: {best_auc:.4f}")
print(f"Best Parameters: {g_best.solution}")

# Save Results to existing table
table_path = "paper_assets/tables/table4_baselines/table4_baselines.csv"
if os.path.exists(table_path):
    df_res = pd.read_csv(table_path, index_col=0, header=[0, 1])
    df_res.loc['WaOA-Optimized LightGBM', ('Recurrence', 'AUC')] = round(best_auc, 4)
    df_res.to_csv(table_path)

# Generate Convergence Plot
history = optimizer.history.list_global_best_fit
auc_history = [1.0 - x for x in history]

plt.figure(figsize=(8, 6))
plt.plot(range(1, len(auc_history) + 1), auc_history, marker='o', linestyle='-', color='#8A2BE2', linewidth=2)
plt.title('Walrus Optimization Algorithm Convergence (LightGBM)', fontsize=14, fontweight='bold')
plt.xlabel('Iteration (Epoch)', fontsize=12)
plt.ylabel('Validation AUC', fontsize=12)
plt.grid(True, alpha=0.3)
os.makedirs('paper_assets/figures/fig16_metaheuristic', exist_ok=True)
plt.savefig('paper_assets/figures/fig16_metaheuristic/waoa_convergence.png', dpi=300, bbox_inches='tight')
print("✅ Convergence Plot saved to paper_assets/figures/fig16_metaheuristic/")
