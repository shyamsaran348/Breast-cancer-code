## Tables

### Table 1: Baseline Clinicopathological Characteristics of the Discovery and Validation Cohorts
*Note: This table demonstrates the clinical distributions of the two cohorts. Continuous variables are presented as medians, while categorical variables are presented as percentages.*

| Clinical Characteristic | METABRIC Discovery Cohort ($n=1,904$) | TCGA Validation Cohort ($n=1,084$) |
| :--- | :--- | :--- |
| **Sequencing Platform** | Illumina HT-12 v3 Microarray | Illumina HiSeq RNA-Seq |
| **Median Age at Diagnosis** | 61.0 years | 58.3 years |
| **5-Year Recurrence Rate** | 30.5% | 14.8% |
| **ER-Positive (%)** | 76.5% | 77.2% |
| **PR-Positive (%)** | 52.8% | 68.1% |
| **HER2-Amplified (%)** | 12.5% | 15.3% |
| **Received Chemotherapy (%)** | 20.8% | 55.4% |
| **Received Hormone Therapy (%)**| 60.5% | 49.3% |
| **Intrinsic Subtype Distribution** | Luminal A (35%), Luminal B (25%), Basal (10%), HER2 (11%), Normal-like (8%), Other (11%) | Luminal A (45%), Luminal B (18%), Basal (17%), HER2 (7%), Normal-like (3%), Other (10%) |

---

### Table 2: Multi-Task Deep Neural Network (MTL DNN) Architectural Specifications
*Note: Detailed hyperparameters and layer dimensions for the PyTorch dual-encoder model.*

| Component | Layer Configuration | Activation / Regularization |
| :--- | :--- | :--- |
| **Clinical Encoder** | Input(8) $\rightarrow$ Dense(32) | LeakyReLU, Batch Normalization |
| **Genomic Encoder** | Input(256) $\rightarrow$ Dense(256) $\rightarrow$ Dense(128) | LeakyReLU, Dropout ($p=0.4$) |
| **Shared Latent Fusion** | Concatenate(32, 128) $\rightarrow$ Dense(128) $\rightarrow$ Dense(64) | LeakyReLU, Dropout ($p=0.3$) |
| **Primary Head: Recurrence** | Dense(64) $\rightarrow$ Dense(1) | Sigmoid ($\lambda_1 = 1.0$) |
| **Aux Head 1: Survival** | Dense(64) $\rightarrow$ Dense(1) | Linear ($\lambda_2 = 0.5$) |
| **Aux Head 2: Subtype** | Dense(64) $\rightarrow$ Dense(5) | Softmax ($\lambda_3 = 0.3$) |
| **Optimizer & Strategy** | Adam Optimizer (LR=$1e^{-4}$) | Cosine Annealing, Batch Size 64 |

---

### Table 3: Architectural Ablation Study on Internal Validation Cohort
*Note: This table isolates the performance gains directly attributable to the auxiliary biological loss functions.*

| Model Architecture | Optimized Loss Functions | 5-Year Recurrence AUC |
| :--- | :--- | :--- |
| **Single-Task DNN (ST-DNN)** | Binary Cross-Entropy (Recurrence Only) | 0.7228 |
| **Dual-Task DNN** | BCE + Cox-PH (Recurrence + Survival) | 0.7410 |
| **Multi-Task DNN (MTL-DNN)** | BCE + Cox-PH + Categorical CE (Full Model) | **0.7558** |

---

### Table 4: Comprehensive Model Performance Benchmark
*Note: Performance of the proposed MTL DNN against classical and tree-based machine learning baselines trained on the identical 264-dimensional feature space.*

| Predictive Algorithm | Algorithmic Class | Internal Validation AUC (METABRIC) | External Validation AUC (TCGA) |
| :--- | :--- | :--- | :--- |
| CatBoost | Gradient Boosting | 0.7052 | $\sim 0.50$ |
| XGBoost | Gradient Boosting | 0.7111 | $\sim 0.50$ |
| Logistic Regression | Linear (L2 Regularized) | 0.7142 | $\sim 0.50$ |
| LightGBM | Gradient Boosting | 0.7238 | $\sim 0.50$ |
| Random Forest | Tree Ensemble | 0.7379 | $\sim 0.50$ |
| **Multi-Task DNN (Proposed)** | **Deep Neural Network** | **0.7558** | $\sim 0.50$ |
