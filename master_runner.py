# %% [markdown]
# # Master Execution Notebook (Data Test Phase)
# Run this notebook in Kaggle to verify data harmonization and execute the baseline pipeline.
# Do not run the MTL PyTorch networks until the data paths and outputs are verified.
# Make sure you have uploaded the zip file containing the scripts as a Kaggle Dataset,
# or uploaded them directly to your `/kaggle/working` directory.

# %%
import os

# Install missing dependencies for Kaggle environment
!pip install pycox lifelines scikit-survival lightgbm catboost torchtuples shap graphviz

# Set up system-level dependency for Graphviz to render SVG/PDF/PNG
!apt-get update && apt-get install -y graphviz

# %%
print("Running Phase 1: Dataset Audit...")
!python 01_dataset_audit.py

print("\nRunning Phase 2: Preprocessing...")
!python 02_preprocessing_pipeline.py

print("\nRunning Phase 3: Baseline Models...")
!python 03_baseline_models.py

print("\n✅ DATA TEST COMPLETE. Please verify artifacts/ and tableS1_matching_report.csv before generating MTL code.")
