# Reproducibility Checklist

## Environment
- **Operating System:** macOS
- **Python Version:** 3.12
- **Key Libraries:** 
  - `torch`
  - `scikit-survival`
  - `numpy`
  - `pandas`
  - `shap`
  - `optuna`

## Datasets
- **METABRIC** (Discovery/Internal Validation): Microarray fluorescence
- **TCGA Pan-Cancer** (External Validation): RNA-Sequencing counts
- **Features Used:** 8 Macroscopic Clinical Variables, 20 curated Breast Cancer Genes (e.g., ESR1, ERBB2, TP53, BRCA1, MKI67).

## Randomization
- 10 distinct random seeds were used for training and evaluation: `[42, 123, 777, 2023, 2024, 2025, 3407, 4000, 5000, 9999]`.
- All seeds are strictly enforced using `config.set_seed(seed)` covering Python, NumPy, and PyTorch PRNGs.

## Execution Order
To fully reproduce the figures, tables, and statistics in the manuscript, execute the pipeline in the following sequence:

1. **Data Preprocessing & Leakage Prevention**
   ```bash
   python3 09_survival_preprocessing.py
   ```
   *Applies strict cohort-specific MinMax scaling to prevent train/test leakage and creates Protocol B (TCGA-specific normalization) splits.*

2. **Multi-Seed Benchmark (Table 2 & Table 3)**
   ```bash
   python3 12_multi_seed_benchmark.py
   ```
   *Trains Classical CoxPH, RSF, DeepSurv, and FT-Transformer across 10 seeds on METABRIC, and evaluates on TCGA.*

3. **Bootstrap Confidence Intervals & Significance Testing**
   ```bash
   python3 14_bootstrap_significance.py
   ```
   *Generates 1,000 bootstrap resamples on the external TCGA predictions to produce 95% CIs and permutation p-values.*

4. **Probabilistic Calibration (IBS)**
   ```bash
   python3 15_calibration_analysis.py
   ```
   *Computes Integrated Brier Score over the 15-year tracking window.*

5. **Kaplan-Meier Stratification (Figure 4)**
   ```bash
   python3 13_km_stratification.py
   ```
   *Computes Hazard Ratios and Log-Rank p-values for predicted High/Low risk cohorts.*

6. **Ensembling & Robustness Optimization (Section 4.3)**
   ```bash
   python3 17_ensemble_benchmark.py
   python3 18_optuna_tuning.py
   python3 19_eval_tuned_ensemble.py
   ```
   *Demonstrates source-cohort overfitting via Optuna and the variance-reducing properties of Rank-Normalized Ensembles.*

7. **Biological Interpretation (Figure 5)**
   ```bash
   python3 08_shap_interpretability.py
   ```
   *Extracts permutation feature importance for the 20 genomic and 8 clinical inputs.*
