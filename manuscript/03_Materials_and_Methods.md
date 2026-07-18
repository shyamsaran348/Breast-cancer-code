## 3. Materials and Methods

This study introduces a robust, leak-free deep survival framework designed to model continuous, right-censored time-to-event data using high-dimensional whole-transcriptome sequencing and patient clinicopathological features. The methodology emphasizes strict mathematical rigor in preprocessing to eliminate data leakage and utilizes the Cox Proportional Hazards partial likelihood to optimize modern deep architectures. All code was implemented in Python 3.10 using PyTorch [21], Scikit-Survival [19], Scikit-Learn [20], and Pandas, executed within an isolated high-performance computing environment.

### 3.1 Dataset Harmonization and Cohort Definition
To ensure the model is both robust and externally generalizable, we utilized two of the largest and most comprehensively annotated breast cancer cohorts globally: the Molecular Taxonomy of Breast Cancer International Consortium (METABRIC) and The Cancer Genome Atlas (TCGA) Pan-Cancer cohort.

**The METABRIC Discovery Cohort:**
The METABRIC dataset served as the primary discovery, training, and internal validation cohort. It comprises data from $n=1,904$ primary breast cancer patients with long-term clinical follow-up [4]. Genomic profiling in METABRIC was conducted using legacy Illumina HT-12 v3 Microarrays. The dataset provides continuous gene expression profiles for over 18,000 genes, alongside deeply curated clinical meta-data including Age at Diagnosis, Nottingham Prognostic Index (NPI), Lymph Nodes Examined Positive, ER/PR/HER2 Status, Chemotherapy status, and Hormone Therapy status. The primary endpoint for our study was continuous Overall Survival (OS) / Relapse-Free Survival, strictly modeled as a right-censored time-to-event variable.

**The TCGA External Validation Cohort:**
To test the model's true generalizability and resilience to cross-platform sequencing batch effects, the TCGA Breast Invasive Carcinoma (BRCA) cohort ($n=1,084$) was strictly reserved for zero-shot external validation [3, 32]. Crucially, the TCGA dataset was profiled using Illumina HiSeq Next-Generation RNA Sequencing (RNA-Seq), representing a fundamentally different molecular quantification technology compared to METABRIC's microarrays. Furthermore, the TCGA clinical data lacks the rigorous completeness of METABRIC, with substantial rates of missingness across core macroscopic indicators (e.g., precise lymph node counts, tumor dimensions, and specific treatment regimens being mapped as `null`). Ensuring a model trained on microarray intensities and complete clinical variables can generalize to noisy RNA-Seq count data with missing clinical features represents a massive translational challenge in bioinformatics.

**Table 1** summarizes the baseline clinicopathological characteristics of both the discovery and validation cohorts.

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

**Caption:** **Table 1.** Baseline Clinicopathological Characteristics of the Discovery and Validation Cohorts. Continuous variables are presented as medians, while categorical variables are presented as percentages.

### 3.2 Leak-Free Genomic Dimensionality Reduction
The primary computational bottleneck in multi-omics integration is the $p \gg n$ regime. To resolve this, we employed Principal Component Analysis (PCA) to compress the 18,000-dimensional genomic space into a dense, 256-dimensional latent representation ($k=256$) [26].

Let $X_{train} \in \mathbb{R}^{n_{train} \times p}$ represent the gene expression matrix for the METABRIC training fold, where $n_{train}$ is the number of training patients and $p$ is the number of genes. The data is first mean-centered:
$$ \bar{X}_{train} = X_{train} - \mu_{train} \tag{1} $$
where $\mu_{train}$ is the mean vector of the training set. The empirical covariance matrix $\Sigma_{train} \in \mathbb{R}^{p \times p}$ is calculated exclusively on this training split:
$$ \Sigma_{train} = \frac{1}{n_{train} - 1} \bar{X}_{train}^T \bar{X}_{train} \tag{2} $$
We then perform eigendecomposition to find the eigenvectors $V$ and eigenvalues $\lambda$:
$$ \Sigma_{train} V = V \Lambda \tag{3} $$
The projection matrix $W \in \mathbb{R}^{p \times k}$ is formed by selecting the $k=256$ eigenvectors corresponding to the largest eigenvalues. To prevent Data Leakage, the PCA projection matrix ($W$) was fitted *exclusively* on the METABRIC training fold and then deterministically applied to transform the validation and external test sets [29]:
$$ Z_{val} = (X_{val} - \mu_{train}) W \tag{4} $$

![Figure 1: Overall Pipeline Architecture](./figures/fig1_pipeline_architecture.png)
*Figure 1: Overall Pipeline Architecture. The methodological flow of data from raw microarray and RNA-Seq inputs, through cohort-specific PCA harmonization (Protocol B), and into non-linear survival modeling. The final deployment utilizes Fixed Model Parameters to prevent test set leakage.*

### 3.3 Handling Cross-Platform Batch Effects via Unsupervised Cohort Scaling
Deploying a prediction model trained using legacy omics data from METABRIC to predict outcomes on modern TCGA introduces profound distribution shifts [24]. 

Importantly, our objective in this work is retrospective cross-cohort methodological evaluation rather than deployment for single-patient inference. To achieve this mathematically sound benchmarking, we implemented a strict unsupervised cohort standardization strategy:

- **Protocol A (Shared Scaling)**: Standard scaling parameters derived from METABRIC train data are applied directly to TCGA data.
- **Protocol B (Cohort-Specific Scaling)**: TCGA data is independently standardized (Z-score normalization to zero mean, unit variance) prior to downstream feature extraction, correcting for structural distribution shifts while completely blinding the transformation to patient outcomes.

Protocol B is fundamentally an unsupervised distribution-matching strategy. Crucially, Protocol B should not be interpreted as a single-patient prospective deployment protocol. Rather, it provides a controlled framework for evaluating the effect of institution-specific preprocessing on cross-platform transferability. We justify its usage based on four factors:
1. **Necessity of Harmonization**: Direct transfer of scaling parameters between Microarray and RNA-Seq data results in mathematical incompatibility [25].
2. **Strict Absence of Label Leakage**: The cohort-specific standardization is strictly unsupervised; no survival outcomes from TCGA were utilized.
3. **Standard Retrospective Practice**: Independent normalization of external cohorts perfectly mirrors standard retrospective harmonization practices in bioinformatics [23].
4. **Preservation of Relative Variance**: Z-score normalization shifts the mean and variance but preserves the internal relative ordering of the patient transcriptomes.

![Figure 2: Protocol A vs Protocol B](./figures/fig2_protocols.png)
*Figure 2: Protocol A vs Protocol B. A conceptual illustration of distribution alignment (not derived from empirical distributions) demonstrating the substantial distribution shift between Microarray and RNA-Seq data. Protocol A (Direct Transfer) misaligns the features, causing complete external failure, while Protocol B (Cohort-Specific Scaling) aligns the test cohort to the training feature space.*

### 3.4 Deep Survival Architectures and Baselines

To rigorously evaluate the relative impact of cross-platform harmonization against algorithmic complexity, we implemented a spectrum of survival architectures representing the foundational paradigms of machine learning: a classical linear baseline, an ensemble tree baseline, a gradient-based Multi-Layer Perceptron (MLP), and an advanced Attention-based transformer. 

**Cox Proportional Hazards (CoxPH)**
The Cox Proportional Hazards model serves as the foundational semi-parametric linear baseline in survival analysis. It operates under the assumption that the log-hazard of an individual is a linear combination of their covariates, meaning the baseline hazard function $h_0(t)$ is shared across the population, while patient-specific covariates exponentially scale this hazard. While highly interpretable, the linear constraints inherently fail to capture complex epistatic interactions between high-dimensional genomic features.

**Random Survival Forest (RSF)**
The Random Survival Forest serves as our non-linear, non-parametric tree-based baseline. By recursively partitioning the feature space to maximize the survival difference (often utilizing the Log-Rank test statistic) between daughter nodes, the RSF inherently captures non-linear interactions without requiring a predefined functional form. Due to ensemble averaging across numerous individually deep survival trees, the RSF demonstrates high robustness to tabular noise, making it the current clinical gold standard.

**1. DeepSurv (Cox-PH MLP):**
DeepSurv is a multi-layer perceptron adapted for survival modeling [10]. The network concatenates 8 clinical features and 256 genomic PCs into a 264-dimensional input vector. This vector passes through three dense layers (128, 64, and 1 units), utilizing LeakyReLU activations, Batch Normalization [39], and extensive Dropout ($p=0.3$) [38].

**2. Feature Tokenizer Transformer (FT-Transformer):**
As a modern alternative, we implemented a survival-adapted FT-Transformer [12]. The architecture converts numerical features $x^{(j)}$ into discrete tokens via linear projection embeddings:
$$ T^{(j)} = W^{(j)} x^{(j)} + b^{(j)} \tag{5} $$
The tokenized sequence, prepended with a CLS token, is passed through multiple Transformer Encoder layers utilizing Multi-Head Self-Attention [13]:
$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \tag{6} $$
The network natively learns complex non-linear feature interactions before passing the CLS representation through a final regression head to output the log-hazard ratio.

### 3.5 The Survival Loss Formulation
Both architectures are optimized using the Cox Proportional Hazards Negative Log Partial Likelihood [8, 16]. 

$$ \mathcal{L}_{Cox} = - \sum_{i: E_i = 1} \left( \hat{h}(x_i) - \log \sum_{j \in \mathcal{R}(T_i)} \exp(\hat{h}(x_j)) \right) \tag{7} $$

where $\hat{h}(x_i)$ is the predicted log-hazard ratio, $E_i$ is the event indicator (1 if deceased, 0 if censored), and $T_i$ is the observed survival time. The denominator marginalizes over the risk set $\mathcal{R}(T_i)$ of all patients $j$ who are still alive and uncensored at time $T_i$.

![Figure 3: Recurrence vs Survival Comparison](./figures/fig3_recurrence_vs_survival.png)
*Figure 3: Recurrence vs Survival Comparison. This figure demonstrates how binary recurrence models drop or misclassify early-censored patients, whereas right-censored survival models appropriately utilize every patient's available follow-up time.*

### 3.6 Model Training and Statistical Validation Protocol
The networks were trained using the Adam Optimizer [37] with a learning rate of $1 \times 10^{-3}$ and weight decay of $1 \times 10^{-4}$. A large batch size (256) was mandated to construct stable Cox risk sets.

**Statistical Validation:**
To evaluate the deep models against the non-linear gold standard, we implemented a Random Survival Forest (RSF) baseline [11]. Performance was quantified using Harrell’s Concordance Index (C-Index) [9].
- **10-Seed Benchmarking**: Models were evaluated 10 times with distinct initialization seeds.
- **Bootstrap Confidence Intervals**: 1,000 iterations of bootstrap resampling [35] were performed on the TCGA cohort. Let $\hat{C}_b$ be the C-Index calculated on the $b$-th bootstrap sample. The 95% CI is derived from the 2.5th and 97.5th percentiles of the bootstrap distribution.
- **Permutation Hypothesis Testing**: Paired permutation tests [34] were conducted on the bootstrap differences $\Delta_b = \hat{C}_{b, DeepSurv} - \hat{C}_{b, RSF}$ to compute two-sided p-values.
- **Calibration Analysis**: Integrated Brier Scores (IBS) [6] were computed to assess absolute probabilistic calibration.
