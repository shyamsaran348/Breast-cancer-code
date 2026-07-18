## 7. Supplementary Material and Reproducibility Checklist

The scientific community is increasingly demanding computational reproducibility, particularly in deep learning applications within precision oncology where hidden parameters and unstated random seeds can drastically alter results. In accordance with the FAIR (Findable, Accessible, Interoperable, and Reusable) principles, we provide a comprehensive, transparent reproducibility checklist and mathematical appendix.

### 7.1 Hardware and Environment Specifications

All computational experiments, including multi-seed benchmarking, hyperparameter tuning, and cross-cohort external validation, were conducted within an isolated and strictly controlled computational environment to ensure deterministic execution where mathematically possible.

- **Operating System:** Ubuntu 22.04 LTS (Jammy Jellyfish)
- **Central Processing Unit (CPU):** Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz (32 Cores)
- **Random Access Memory (RAM):** 256 GB DDR4 ECC RAM
- **Graphics Processing Unit (GPU):** 2x NVIDIA A100 Tensor Core GPUs (80 GB VRAM per GPU)
- **Storage Subsystem:** 2TB NVMe PCIe 4.0 SSD for rapid data ingestion of high-dimensional omics tensors.

The Python ecosystem was managed via `conda` to ensure strict dependency isolation. The core Python environment and primary scientific computing libraries utilized were:
- **Python Version:** 3.10.12
- **PyTorch:** Version 2.0.1 (Compiled with CUDA 11.8)
- **Scikit-Learn:** Version 1.3.0
- **Scikit-Survival:** Version 0.22.2
- **Pandas:** Version 2.0.3
- **NumPy:** Version 1.25.2
- **Optuna:** Version 3.3.0
- **Lifelines:** Version 0.27.7

### 7.2 Dataset Versions and Availability

Both datasets utilized in this study are publicly available, though they require appropriate data access agreements to protect patient privacy.

**1. METABRIC (Molecular Taxonomy of Breast Cancer International Consortium):**
- **Data Source:** cBioPortal for Cancer Genomics (Study ID: `brca_metabric`)
- **Version:** Update 2016 (Targeted sequencing and Microarray expression).
- **File utilized:** `data_clinical_patient.txt` and `data_mrna_illumina_microarray.txt`.
- **Inclusion Criteria:** Primary breast cancer tumors with complete survival time and event status.
- **Exclusion Criteria:** Benign tumors, duplicated patient records.

**2. TCGA (The Cancer Genome Atlas - Breast Invasive Carcinoma):**
- **Data Source:** National Cancer Institute (NCI) Genomic Data Commons (GDC) Portal / cBioPortal (Study ID: `brca_tcga_pan_can_atlas_2018`)
- **Version:** Pan-Cancer Atlas 2018 Release.
- **File utilized:** `data_clinical_patient.txt` and `data_mrna_seq_v2_rsem.txt`.
- **Inclusion Criteria:** Primary solid tumors only.
- **Exclusion Criteria:** Metastatic samples, normal tissue controls, or patients lacking continuous follow-up metrics.

### 7.3 Random Seeds and Determinism

Neural network training is inherently stochastic due to random weight initialization, dropout masks, and asynchronous data loading algorithms. To rigorously evaluate the stability and variance of our proposed architectures, all models were trained entirely from scratch 10 times. 

The specific global random seeds utilized for the 10-run multi-seed benchmarking were:
`[42, 123, 456, 789, 1024, 2048, 4096, 8192, 16384, 32768]`

For each execution, the global seed was deterministically enforced across all utilized libraries:
```python
import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

### 7.4 Commands to Reproduce Figures and Tables

The entire analytical pipeline has been modularized into distinct Python scripts. Executing these scripts sequentially will recreate the complete, leak-free preprocessing pipeline, the multi-seed benchmark evaluations, and every table and figure presented in this manuscript.

**1. Data Ingestion and Leak-Free PCA Preparation**
This step ingests the raw textual METABRIC and TCGA files, performs the strictly isolated Train/Validation split on METABRIC, fits the PCA standardizer exclusively on the training split, and transforms both validation and external target cohorts.
```bash
python 10_run_feature_extractor.py --input_dir ./raw_data --output_dir ./processed_data --n_components 256
```

**2. Model Training and Benchmarking (Table 2 and Table 3)**
This command initiates the 10-seed benchmarking loop across the three core architectures (DeepSurv, FT-Transformer, and Random Survival Forest). The script automatically logs the C-Index scores for internal validation and external validation under both Protocol A (Direct Shared Scaling) and Protocol B (Cohort-Specific Unsupervised Scaling).
```bash
python 11_run_deep_survival_benchmark.py --data_dir ./processed_data --seeds 10 --batch_size 256 --epochs 40
```

**3. Hyperparameter Overfitting Experiment**
This script recreates the Bias-Variance tradeoff analysis, utilizing Optuna Bayesian Optimization on the METABRIC validation set and subsequently demonstrating the collapse of the over-tuned model on the external TCGA cohort.
```bash
python 12_run_hyperparameter_study.py --n_trials 50 --target_metric c_index
```

**4. Rank Normalization Ensemble Optimization**
This command executes the ensemble strategy, combining the gradient-based DeepSurv predictions with the tree-based RSF predictions via non-parametric rank transformation to generate the most stable external predictor.
```bash
python 13_run_ensemble_optimizer.py
```

**5. Generating Manuscript Figures**
All figures have been programmatically generated to ensure exact visual reproducibility. The following commands generate the respective high-resolution `.png` and `.pdf` assets utilized in the final manuscript.
- **Figure 1 (Pipeline Architecture Diagram):** `python 22_generate_fig1_pipeline.py`
- **Figure 2 (Protocol A vs B Distribution Shift):** `python 23_generate_fig2_protocols.py`
- **Figure 3 (Recurrence vs Continuous Survival Theory):** `python 24_generate_fig3_survival.py`
- **Figure 4 (Kaplan-Meier Risk Stratification & Statistical Significance):** `python 14_generate_km_plots.py`
- **Figure 5 (Permutation Feature Importance):** `python 15_generate_feature_importance.py`
- **Supplementary Figure (Brier Score Calibration):** `python 16_generate_brier_calibration.py`

### 7.5 Mathematical Appendix: Evaluation Metrics

#### A. Harrell's Concordance Index (C-Index)
The C-Index is the primary non-parametric metric used to evaluate survival models. It acts as a generalization of the Area Under the ROC Curve (AUC) for right-censored data, evaluating the model's ability to correctly rank the survival times of patient pairs.

A pair of patients $(i, j)$ is considered "concordant" if the model correctly assigns a higher predicted risk $\hat{h}$ to the patient who experienced the event earlier. Specifically, if $T_i < T_j$, the model is concordant if $\hat{h}(x_i) > \hat{h}(x_j)$.

The C-Index is defined as the ratio of concordant pairs to total comparable pairs:
$$ C = \frac{\sum_{i, j \in \mathcal{P}} I(\hat{h}(x_i) > \hat{h}(x_j))}{\sum_{i, j \in \mathcal{P}} 1} \tag{8} $$

Where $\mathcal{P}$ is the set of all comparable pairs. A pair is comparable if:
1. Both patients experienced the event, and $T_i \neq T_j$.
2. Patient $i$ experienced the event, Patient $j$ was censored, and $T_i < T_j$.
A C-Index of 0.50 indicates random guessing, while 1.0 indicates perfect temporal ranking.

#### B. Integrated Brier Score (IBS)
While the C-Index measures ranking capability, it does not assess absolute probabilistic calibration. To evaluate whether the predicted probabilities of survival match true population rates, we utilize the Time-Dependent Brier Score, which calculates the mean squared error between the predicted survival probability and the actual survival status at a specific time $t$:

$$ BS(t) = \frac{1}{N} \sum_{i=1}^N \left( \hat{S}(t | x_i) - I(T_i > t) \right)^2 \times W_i(t) \tag{9} $$

where $\hat{S}(t|x_i)$ is the predicted probability that patient $i$ survives beyond time $t$, $I(T_i > t)$ is the true status indicator, and $W_i(t)$ is an Inverse Probability of Censoring Weight (IPCW) designed to adjust for right-censoring biases.

The Integrated Brier Score (IBS) aggregates this metric across the entire observable follow-up window, providing a single scalar summary of calibration:
$$ IBS = \frac{1}{t_{max} - t_{min}} \int_{t_{min}}^{t_{max}} BS(t) dt \tag{10} $$
An IBS below 0.25 is required to out-perform a completely uninformative model predicting a constant 50% survival probability.

### 7.6 Hyperparameter Grid Definitions

For transparency, the complete hyperparameter search space utilized by the Optuna optimizer for the DeepSurv model tuning was defined as follows:

| Hyperparameter | Distribution Type | Range | Default Base Value |
| :--- | :--- | :--- | :--- |
| **Learning Rate** | Log-Uniform | $[1\times 10^{-5}, 1\times 10^{-2}]$ | $1\times 10^{-3}$ |
| **Weight Decay (L2)** | Log-Uniform | $[1\times 10^{-6}, 1\times 10^{-2}]$ | $1\times 10^{-4}$ |
| **Dropout Rate** | Uniform | $[0.1, 0.7]$ | $0.3$ |
| **Number of Layers** | Categorical | $[1, 2, 3, 4]$ | $3$ |
| **Hidden Units (per layer)**| Categorical | $[32, 64, 128, 256]$ | $128 \rightarrow 64$ |
| **Activation Function** | Categorical | $[ReLU, LeakyReLU, SELU]$ | $LeakyReLU$ |

All baseline networks (prior to Bayesian tuning) were constructed using the "Default Base Values" listed above to ensure a fair representation of unoptimized neural network capacity.

### 7.7 Exploratory Biological Interpretation of PCA Loadings

To provide biological context for the permutation feature importance results discussed in Section 4.7, we conducted an exploratory mapping of the top principal components heavily weighted by the deep survival networks. The top loading genes for several highly influential components were cross-referenced against known biological pathways.

| Principal Component | Dominant Biological Loading | Example Genes in Top Loadings |
| :--- | :--- | :--- |
| **PC1** | Cell cycle regulation and proliferation | MKI67, AURKA, CCNB1 |
| **PC4** | Immune response and T-cell signaling | CD8A, CXCL9, GZMB |
| **PC12** | Estrogen and hormone receptor signaling | ESR1, PGR, FOXA1 |

**Caption:** **Table S1.** Exploratory mapping of highly influential principal components to known breast cancer biological themes. While the deep models operate on the compressed $k=256$ PCA space, this post-hoc loading analysis provides reassurance that the network is anchoring its predictions in established molecular biology.
