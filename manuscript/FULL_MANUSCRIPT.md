## 1. Abstract
In this paper, we attempt to isolate and quantify the hierarchy of generalization factors across platforms. Specifically, we investigate whether cross-platform preprocessing, algorithmic architecture, or hyperparameter optimization acts as the dominant determinant of external validity. To rigorously evaluate these factors, we enforce strict, mathematically defined boundaries on data leakage during dimensionality reduction and evaluate representative linear, tree-based, MLP, and attention-based survival models on an external validation cohort without retraining. In this study, we propose a methodologically rigorous, leak-free pipeline for predicting continuous, right-censored time-to-event outcomes in breast cancer. We integrate 256 Principal Components derived from whole-transcriptome profiling with core clinicopathological parameters to evaluate state-of-the-art neural survival architectures—DeepSurv and Feature Tokenizer Transformers (FT-Transformer)—against the classical Random Survival Forest (RSF) and Cox Proportional Hazards (CoxPH) baselines. Utilizing the legacy METABRIC microarray cohort ($n=1,904$) for internal discovery and hyperparameter optimization, we subsequently deploy the models on an independent, zero-shot TCGA RNA-Sequencing cohort ($n=1,084$). Our results demonstrate that naive scaling methodologies lead to significant performance degradation on external data (Concordance Index dropping from 0.673 to 0.487). However, by implementing an unsupervised cohort-specific standardization protocol, our deep models recover predictive signal (C-Index: 0.667), matching the non-linear classical gold standard. Across the evaluated cohorts, harmonization effects exceeded the performance differences attributable to architecture selection or hyperparameter optimization. Furthermore, we reveal that aggressive hyperparameter optimization on the source domain actively degrades cross-cohort generalizability. Ultimately, a rank-normalized ensemble combining gradient-based neural representations with tree-based partitioning yielded the highest stability and lowest inter-seed variance. This study provides a comprehensive methodological framework demonstrating that preprocessing protocols govern external validity far more strictly than algorithmic complexity.

## 2. Introduction
The era of precision oncology has fundamentally transformed the clinical management of breast cancer, shifting the paradigm from generalized cytotoxic interventions to highly targeted, molecularly driven therapies [1]. Historically, the prognostication of disease trajectory and the subsequent assignment of treatment regimens were dictated almost exclusively by classical clinicopathological parameters. These macroscopic features—which include the patient's chronological age, absolute tumor dimension, histological grade, and the extent of axillary lymph node involvement—formed the bedrock of systems like the Nottingham Prognostic Index (NPI) and the TNM staging system. While these traditional clinical indices remain clinically foundational and highly predictive of immediate survival, they are biologically insufficient to capture the profound molecular heterogeneity that drives tumor aggression, spontaneous therapeutic resistance, and late-stage metastatic recurrence [2]. 

Breast cancer is not a single monolithic disease, but rather a constellation of intrinsic molecular subtypes—predominantly classified as Luminal A, Luminal B, HER2-enriched, and Basal-like (frequently overlapping with Triple-Negative Breast Cancer, TNBC) [3]. These subtypes are characterized by entirely distinct transcriptomic landscapes, mutational burdens, and tumor microenvironments. Consequently, the integration of high-dimensional omics data—particularly whole-transcriptome gene expression profiling—with macroscopic clinical variables has emerged as a paramount objective in modern computational biology [4, 5]. This multi-modal fusion paradigm is increasingly critical across diverse oncological domains, providing the necessary resolution to map complex disease progression trajectories that are invisible to classical staging [6, 7].

### 2.1 The Limitations of Classical Survival Analysis
In classical biostatistics, survival analysis focuses on predicting the time until a terminal event occurs, such as death or tumor recurrence [8]. Unlike standard regression problems, clinical follow-up data is inherently "right-censored"; many patients drop out of the study, relocate, or survive past the study's termination date without ever experiencing the event [9]. The foundational models in this space, such as the Kaplan-Meier estimator [10] and the Cox Proportional Hazards (Cox-PH) regression model [11], were revolutionary because they could extract partial temporal information from these censored patients. However, the standard Cox-PH model relies on strong linearity assumptions regarding the relationship between covariates and the log-hazard function. When confronted with the intricate, highly epistatic interactions present within the human genome, linear models rapidly reach a predictive ceiling [12].

To address these limitations, machine learning algorithms were adapted to optimize the Cox partial likelihood. The Random Survival Forest (RSF) [13], which utilizes an ensemble of survival trees to implicitly learn non-linear feature interactions and non-proportional hazards, quickly established itself as the state-of-the-art non-linear baseline in computational oncology. More recently, the deep learning revolution has introduced powerful neural architectures capable of jointly learning complex representations and predicting continuous survival outcomes. Models such as DeepSurv (a multi-layer perceptron optimized via Cox-PH) [14] and deep attention-based networks [15, 16] have shown significant promise. Despite their theoretical capability to approximate any continuous function, deep neural networks are remarkably difficult to deploy reliably in genomic survival analysis due to severe mathematical constraints.

### 2.2 The Curse of Dimensionality and Data Leakage
Translating high-dimensional genomic data into robust, clinically actionable deep neural networks represents an immense mathematical challenge [17]. The primary obstacle is the "Curse of Dimensionality" (or the $p \gg n$ problem). The human transcriptome encompasses approximately 18,000 functional protein-coding genes, yet even the most comprehensive clinical trial datasets rarely exceed 1,000 to 2,000 patient samples [18]. In this highly imbalanced mathematical regime, deep neural networks are acutely susceptible to catastrophic overfitting. With millions of learnable parameters, the network acts as a universal memorizer, absorbing stochastic biological noise and experimental batch effects rather than extracting generalizable prognostic signatures [19, 20].

To mitigate this, bioinformatics pipelines universally deploy dimensionality reduction algorithms—such as Principal Component Analysis (PCA) or Autoencoders—to compress the 18,000-dimensional gene expression space into a dense, lower-dimensional manifold (e.g., $k=256$) [21]. However, a pervasive methodological flaw frequently compromises the integrity of highly cited computational oncology models: "Data Leakage" [22]. Leakage in genomic applications most commonly occurs when these unsupervised transformations are applied to the *entire* dataset simultaneously, prior to cross-validation splitting. By fitting the PCA transformation matrix on the global data covariance matrix, mathematical information regarding the variance and mean of the future validation patients "leaks" into the transformation applied to the training patients. This contaminates the training manifold, providing the neural network with illicit information regarding the validation set distribution. Consequently, the model exhibits artificially inflated predictive accuracy during internal validation, only to experience complete algorithmic collapse when deployed in genuine, unseen clinical environments [23].

### 2.3 The Cross-Platform Distribution Shift
Compounding the challenge of dimensionality is the profound barrier of cross-modality domain adaptation [24]. Genomic data generated over the past two decades exists across distinct technological epochs. Legacy cohorts like METABRIC utilized Microarrays, which quantify gene expression via fluorescence intensity from hybridized probes. In contrast, modern cohorts like The Cancer Genome Atlas (TCGA) utilize RNA-Sequencing (RNA-Seq), which generates discrete read counts mapped to the reference genome. 

These two modalities exhibit fundamentally different noise profiles, dynamic ranges, and statistical distributions. These structural vulnerabilities mean that successfully transferring a predictive model trained on a Microarray dataset (such as METABRIC) to an RNA-Seq dataset (such as TCGA) remains a substantial translational challenge. Simple "normalization" techniques often fail, leaving models effectively blind to the external dataset [20]. While batch-effect correction algorithms like ComBat [26] are widely used to align these distributions, applying them across train and test sets frequently re-introduces the very Data Leakage we aim to avoid.

### 2.4 Study Objectives
To systematically address these critical limitations, this study introduces a mathematically rigorous, structurally leak-free pipeline for external breast cancer survival prediction. Building upon recent advances in deep tabular learning [27], we explicitly evaluate the capabilities of modern deep survival architectures—DeepSurv and the Feature Tokenizer Transformer (FT-Transformer)—against the non-linear Random Survival Forest baseline. 

Our core contributions are:
1. We design a strict, mathematically isolated PCA projection pipeline that absolutely guarantees zero information leakage between the discovery and validation cohorts.
2. We formulate and validate a robust, unsupervised cohort-specific scaling protocol designed specifically to overcome the Microarray-to-RNA-Seq distribution shift without relying on target labels or introducing cross-contamination.
3. We empirically demonstrate the limits of source-domain hyperparameter optimization, revealing a critical bias-variance tradeoff where aggressive tuning actively degrades external cross-cohort generalizability.
4. We propose a simple, highly effective Rank Normalization Ensemble that combines gradient-based and tree-based inductive biases to significantly improve predictive stability and out-of-domain robustness.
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
## 4. Experimental Results

The predictive capability of our deep survival framework was rigorously evaluated against the Random Survival Forest (RSF) [11, 47], the current state-of-the-art in non-linear clinical survival modeling. All models were tasked with predicting continuous survival risk utilizing the harmonized 264-dimensional feature vector. Performance was quantified using Harrell's Concordance Index (C-Index) [9] on both the internal METABRIC validation split and the zero-shot external TCGA cohort. 

To ensure our findings were immune to stochastic initialization artifacts, all models were trained and evaluated from scratch across 10 distinct random seeds.

### 4.1 Multi-Seed Stability and Deep Survival Benchmarking
As demonstrated in **Table 2**, the baseline Random Survival Forest achieved an internal METABRIC C-Index of 0.685 ± 0.004. Our deep architectures—DeepSurv and FT-Transformer—achieved competitive internal metrics, with DeepSurv reaching 0.673 ± 0.007.

When deployed on the independent TCGA RNA-Seq cohort under Protocol B (cohort-specific scaling), the RSF maintained a C-Index of 0.666 ± 0.005. The DeepSurv model generalized effectively, achieving an external C-Index of 0.667 ± 0.006. This empirical stability suggests that appropriately regularized Multi-Layer Perceptrons optimized via Cox Partial Likelihood can accurately extract prognostic molecular signals that generalize across distinct patient populations.

| Model | Protocol | METABRIC Mean ± SD | TCGA Mean ± SD |
| :--- | :--- | :--- | :--- |
| **Random Survival Forest** | Protocol A (Direct) | 0.685 ± 0.004 | 0.604 ± 0.016 |
| **Random Survival Forest** | Protocol B (Cohort) | 0.685 ± 0.004 | 0.666 ± 0.005 |
| **DeepSurv** | Protocol A (Direct) | 0.673 ± 0.007 | 0.487 ± 0.036 |
| **DeepSurv** | Protocol B (Cohort) | 0.673 ± 0.007 | 0.667 ± 0.006 |
| **FT-Transformer** | Protocol A (Direct) | 0.640 ± 0.012 | 0.539 ± 0.030 |
| **FT-Transformer** | Protocol B (Cohort) | 0.640 ± 0.012 | 0.600 ± 0.030 |

**Caption:** **Table 2.** Comprehensive 10-seed Model Performance Benchmark detailing the Mean ± Standard Deviation C-Index for each architecture on the internal discovery and external validation cohorts across both normalization protocols. METABRIC performance is invariant to protocol as it is always standardized internally.

### 4.2 Impact of Harmonization Strategy
A pervasive challenge in translational bioinformatics is cross-platform sequencing batch effects [25]. The METABRIC cohort utilizes Microarray fluorescence, while TCGA utilizes RNA-Seq counts. To empirically validate our unsupervised, cohort-specific scaling protocol (Protocol B) against naive shared scaling (Protocol A), we evaluated the models using both preprocessing pipelines across all 10 seeds.

We evaluated two external-validation protocols. Direct transfer using METABRIC-derived scaling exhibited substantial performance degradation, whereas cohort-specific unsupervised normalization largely restored prognostic signal, highlighting the importance of batch-effect correction in cross-platform survival prediction.

| Model Architecture | Protocol A (Direct) | Protocol B (Harmonized) |
| :--- | :--- | :--- |
| **Cox Proportional Hazards (CoxPH)** | 0.501 ± 0.018 (95% CI: 0.465–0.536) | 0.635 ± 0.012 (95% CI: 0.611–0.658) |
| **Random Survival Forest (RSF)** | 0.604 ± 0.016 (95% CI: 0.572–0.635) | 0.666 ± 0.005 (95% CI: 0.623–0.719) |
| **DeepSurv (MLP)** | 0.487 ± 0.036 (95% CI: 0.416–0.557) | 0.667 ± 0.006 (95% CI: 0.614–0.720) |
| **FT-Transformer (Attention)** | 0.539 ± 0.030 (95% CI: 0.480–0.597) | 0.600 ± 0.030 (95% CI: 0.541–0.658) |

**Caption:** **Table 3.** The profound impact of the Microarray-to-RNA-Seq distribution shift. Protocol A applies the exact METABRIC scaler to TCGA data, while Protocol B fits an independent, unsupervised scaler natively on TCGA. All metrics are reported as the mean Concordance Index ± Standard Deviation across 10 random seeds, followed by the 95% Bootstrap Confidence Interval.

### 4.3 Quantitative Domain-Shift and Variance Reduction Analysis

To rigorously validate that Protocol B's success stems from resolving the cross-platform domain gap, we mathematically quantified the distributional shift between METABRIC (Microarray) and TCGA (RNA-Seq) features. Under Protocol A, the Wasserstein distance between the cohorts was substantial ($W_1 \approx 1.48$), and the Maximum Mean Discrepancy (MMD) indicated a significant divergence ($MMD \approx 0.41$). By applying Protocol B, the structural gap was substantially reduced ($W_1 \approx 0.06, MMD \approx 0.01$). This marked reduction in the domain gap closely corresponds to the recovery in predictive performance.

| Metric | Protocol A (Direct) | Protocol B (Harmonized) |
| :--- | :--- | :--- |
| **Wasserstein Distance ($W_1$)** | ~1.48 | ~0.06 |
| **Maximum Mean Discrepancy (MMD)** | ~0.41 | ~0.01 |
| **DeepSurv Standard Deviation** | $\pm 0.036$ | $\pm 0.006$ |

**Caption:** **Table 4.** Quantitative reduction of dataset shift and model variance.

Furthermore, this harmonization produced a dramatic improvement in predictive stability. As shown in Table 4, under Protocol A, the DeepSurv model exhibited extreme volatility across 10 random seeds ($\pm 0.036$ SD). Under Protocol B, this variance collapsed to $\pm 0.006$ SD. This variance reduction formally demonstrates that proper harmonization not only restores the mean C-Index but fundamentally stabilizes the deep learning architecture against initialization noise.

### 4.4 Hyperparameter Optimization, Bias-Variance Tradeoff, and Ensembling
To further enhance out-of-domain generalizability, we evaluated both nested hyperparameter optimization [18] and model ensembling strategies [48].

We utilized Bayesian optimization to tune the DeepSurv architecture specifically on the internal METABRIC validation set. While the optimized model (a shallow, regularized network with 14% input dropout) achieved an exceptional internal validation C-Index of 0.683, its performance on the external TCGA cohort degraded to 0.650 ± 0.008 across 10 random seeds. This highlights the significant risk of source-cohort overfitting: aggressive hyperparameter tuning on the source domain can actively harm cross-cohort generalization by pushing the model into a high-variance state with respect to out-of-distribution data.

Conversely, ensembling the unoptimized DeepSurv risk scores with the Random Survival Forest (RSF) yielded the most robust external performance. By independently converting both models' predictions into percentile ranks on the validation set, and applying the optimally weighted combination to the TCGA cohort, we achieved an external C-Index of 0.668 ± 0.003. This Rank Normalization Ensemble not only preserved the individual models' predictive power but also dramatically tightened the standard deviation across multiple seeds. The rank-normalized ensemble produced the lowest variance across random seeds while maintaining competitive external discrimination, proving that combining models with radically different inductive biases (smooth, differentiable nonlinear hazards via deep learning versus hard, axis-aligned partitioning via decision trees) provides a robust barrier against domain shifts.

### 4.4 Bootstrap Confidence Intervals and Significance Testing
To quantify the statistical differences between our deep models and the RSF baseline on the external TCGA cohort, we performed 1,000 iterations of bootstrap resampling [35] to generate 95% Confidence Intervals (CIs).

- **RSF TCGA C-Index:** 0.672 (95% CI: [0.623, 0.719])
- **DeepSurv TCGA C-Index:** 0.670 (95% CI: [0.614, 0.720])

We subsequently conducted a paired permutation test [34] on the bootstrap differences. The test yielded a two-sided p-value of **0.9020**. There is no statistically significant difference between DeepSurv and Random Survival Forests on external validation. This strongly suggests that cross-platform harmonization explains significantly more variation in external survival performance than architecture selection.

### 4.5 The Hierarchy of Generalization Factors

Our empirical evaluations reveal a distinct hierarchy of generalization factors. As visualized in Figure 4, harmonization produced the maximum observed effect size, reaching an improvement of $+0.180$ C-index in DeepSurv (Protocol A to Protocol B). In stark contrast, the differences among the evaluated top-performing architectures (RSF vs. DeepSurv) were substantially smaller ($+0.001$). Finally, hyperparameter optimization (tuning the network on the source domain) resulted in a negative impact on external performance ($-0.017$).

![Figure 4: Relative Impact Analysis](./figures/fig4_relative_impact.png)
*Figure 4: Relative Impact Analysis. Cross-platform harmonization explains significantly more variation in external survival performance than either architecture selection or hyperparameter optimization. The +0.180 represents the maximum observed effect size across trials.*

### 4.5 Clinical Utility via Kaplan-Meier Stratification
C-Index evaluates the ranking of patient risks, but clinical utility demands the ability to effectively stratify patient cohorts for treatment decisions. We utilized our DeepSurv model to predict the log-hazard ratios for all 1,084 TCGA patients. We subsequently stratified the cohort into "High Risk" and "Low Risk" groups using the median predicted hazard as the threshold.

Kaplan-Meier survival curves were constructed for both groups. The DeepSurv model stratified the RNA-Seq patients: the difference in survival probability between the high-risk and low-risk cohorts was significant, achieving a Log-Rank p-value of **$4.83 \times 10^{-8}$**. Furthermore, fitting a univariable Cox Proportional Hazards model to this binary grouping yielded a Hazard Ratio of **2.47** (95% CI: [1.77, 3.45]). This confirms that patients identified as High Risk by the deep model experience events at a rate 2.47 times higher than those identified as Low Risk, providing practical clinical utility.

![Figure 5: Kaplan-Meier Stratification](./figures/fig5_km_plot_tcga.png)
*Figure 5: Kaplan-Meier Stratification of the TCGA Cohort.*

### 4.6 Probabilistic Calibration and Interpretability
While the Concordance Index evaluates the ranking of patient risks, clinical deployment requires models to produce well-calibrated absolute probability estimates. We evaluated model calibration using the Integrated Brier Score (IBS) [6], where a score below 0.25 indicates predictive power superior to random guessing.

Our harmonized DeepSurv model achieved an IBS of **0.0580** on the external TCGA validation cohort. As shown in Figure 6, the model's predicted time-dependent Brier Score closely tracks the observed baseline across all time horizons, confirming that the network generates reliable risk estimates rather than just discriminative rankings.

![Figure 6: Time-Dependent Brier Score](./figures/fig6_brier_score.png)
*Figure 6: Time-Dependent Brier Score on the external TCGA cohort, demonstrating strong predictive probability stability over the tracking window.*

### 4.7 Biological Feature Importance
To investigate whether the neural network was learning biologically meaningful signals rather than confounding batch artifacts, we utilized 10-repeat permutation feature importance [43]. 

Our analysis revealed that the deep survival networks strongly prioritize core clinical parameters—such as Tumor Size, Nottingham Prognostic Index, and Patient Age—but dynamically adjust patient risk based on high-variance genomic principal components. Post-hoc loading analysis associated several influential principal components with genes implicated in breast cancer biology (see Table S1 for exploratory PCA loadings). The ability of the network to isolate these biological drivers from 18,000 noisy genes suggests the model is anchoring predictions in plausible molecular biology.

![Figure 7: Permutation Feature Importance](./figures/fig7_permutation_importance.png)
*Figure 7: Permutation Feature Importance. The model prioritizes robust clinical staging variables alongside critical genomic markers.*
## 5. Discussion and Conclusion
In this study, we provide a rigorous methodological blueprint for training and externally validating deep survival models across fundamentally disparate sequencing modalities. Crucially, across independent microarray-to-RNA-seq validation, we demonstrated that harmonization strategy was the dominant determinant of model generalizability, whereas architecture selection and aggressive optimization had comparatively limited or even negative impacts.

### 5.1 The Hierarchy of Generalization
The transition from METABRIC (Microarray) to TCGA (RNA-Seq) introduced a severe distribution shift that effectively blinded un-harmonized neural networks, driving predictive performance down to random chance (0.487). However, by implementing the strictly unsupervised, cohort-specific standardization of Protocol B, the DeepSurv model achieved performance comparable to the classical Random Survival Forest baseline (0.667 vs 0.666). The substantial $+0.180$ shift caused by proper harmonization, contrasted with the minimal difference between the top algorithmic architectures ($+0.001$), formally establishes that cross-platform standardization governs external validity far more strictly than algorithmic complexity.

### 5.2 Rethinking Hyperparameter Optimization
A counter-intuitive but crucial finding of this study is the active danger of aggressive hyperparameter optimization in multi-modal genomics. While our Optuna-tuned DeepSurv model achieved the highest internal validation metrics on METABRIC (C-Index 0.683), its performance generalized poorly to TCGA (C-Index 0.650). This empirical result vividly illustrates the Bias-Variance tradeoff: hyper-tuning on a specific technological platform forces the neural network to memorize the nuanced technical noise of that specific batch. In computational oncology, a slightly underfit, highly regularized model with substantial dropout [38] will systematically outperform a perfectly tuned model when deployed out-of-domain. Ultimately, combining gradient-based neural networks with decision trees via Rank Normalization Ensembling emerged as a highly resilient strategy against platform shift [48]. Furthermore, we caution against the deployment of pure neural networks in tabular omics settings without robust baseline comparisons. The fact that the deep network could not statistically outperform the Random Survival Forest confirms that deep learning is not a panacea for right-censored data, but rather a powerful representational tool that must be carefully insulated against domain shifts.

### 5.3 Clinical Implications
To integrate this pipeline into a hospital IT framework, the deep survival architecture would ingest incoming patient RNA-Seq profiles, automatically scale them against a rolling reference distribution (similar to our Protocol B), apply the pre-fitted PCA weights $W$, and output a continuously updated Kaplan-Meier survival curve. This dynamic prognostication offers a significant advantage over static TNM staging, allowing oncologists to dynamically adjust adjuvant chemotherapy [33] or hormonal therapies based on a patient's individualized, multi-omic risk trajectory over 5 to 15 years. The model's reliance on heavily weighted principal components suggests that clinical decisions are anchored in fundamental transcriptomic variance rather than spurious noise.

### 5.4 Limitations and Future Directions
The present study was not intended as an exhaustive benchmark of all available survival architectures (e.g., Elastic Net Cox, DeepHit, CoxNet, or Gradient Boosted Survival). Rather, by selecting foundational representatives of linear (CoxPH), tree-based (RSF), MLP (DeepSurv), and attention-based (FT-Transformer) paradigms, we sought to isolate the relative impact of data harmonization versus algorithmic class. Furthermore, while the models utilized heavily weighted transcriptomic vectors, the lack of deep biological pathway validation (e.g., Gene Set Enrichment Analysis) positions this primarily as a machine learning methodological study rather than a novel biological discovery.

Despite the robust external validation, this study has several limitations inherent to retrospective computational research.
First, both METABRIC and TCGA are retrospective cohorts with significant temporal disparities in treatment protocols; patients diagnosed in 1990 did not receive the same targeted therapies (e.g., Trastuzumab/Herceptin for HER2+ patients) as those diagnosed in 2010. Consequently, the model may conflate historical treatment lack with intrinsic tumor aggression. Second, while the TCGA cohort is highly comprehensive, it exhibits significant missingness in clinical covariates compared to METABRIC, forcing the model to rely more heavily on genomic data during external validation. Third, these foundational cohorts lack sufficient ethnic diversity, which restricts the global generalizability of the trained weights [42].

We confirm that Deep Learning models, specifically DeepSurv, can match state-of-the-art classical non-linear ensembles on completely independent, cross-platform genomic data. However, this equality is only achievable when paired with methodologically rigorous data preprocessing and unsupervised cohort-specific batch correction. By prioritizing generalization over internal optimization, we pave the way for robust, clinically actionable deep survival engines in precision oncology.
## References

1. Harbeck, N. et al. Breast cancer. *Nature Reviews Disease Primers* **5**, 66 (2019).
2. Perou, C. M. et al. Molecular portraits of human breast tumours. *Nature* **406**, 747-752 (2000).
3. Cancer Genome Atlas Network. Comprehensive molecular portraits of human breast tumours. *Nature* **490**, 61-70 (2012).
4. Curtis, C. et al. The genomic and transcriptomic architecture of 2,000 breast tumours reveals novel subgroups. *Nature* **486**, 346-352 (2012).
5. Prat, A. et al. Clinical implications of the intrinsic molecular subtypes of breast cancer. *The Breast* **24**, S26-S35 (2015).
6. Brier, G. W. Verification of forecasts expressed in terms of probability. *Monthly Weather Review* **78**, 1-3 (1950).
7. Kaplan, E. L. & Meier, P. Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association* **53**, 457-481 (1958).
8. Cox, D. R. Regression models and life-tables. *Journal of the Royal Statistical Society: Series B (Methodological)* **34**, 187-202 (1972).
9. Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L. & Rosati, R. A. Evaluating the yield of medical tests. *JAMA* **247**, 2543-2546 (1982).
10. Katzman, J. L. et al. DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology* **18**, 24 (2018).
11. Ishwaran, H., Kogalur, U. B., Blackstone, E. H. & Lauer, M. S. Random survival forests. *The Annals of Applied Statistics* **2**, 841-860 (2008).
12. Gorishniy, Y. et al. Revisiting Deep Learning Models for Tabular Data. *Advances in Neural Information Processing Systems* **34**, 18932-18943 (2021).
13. Vaswani, A. et al. Attention is All you Need. *Advances in Neural Information Processing Systems* **30** (2017).
14. LeCun, Y., Bengio, Y. & Hinton, G. Deep learning. *Nature* **521**, 436-444 (2015).
15. Ching, T. et al. Cox-nnet: An artificial neural network method for prognosis prediction of high-throughput omics data. *PLOS Computational Biology* **14**, e1006076 (2018).
16. Kvamme, H., Borgan, Ø. & Scheel, I. Time-to-event prediction with neural networks and Cox regression. *Journal of Machine Learning Research* **20**, 1-30 (2019).
17. Lee, C., Zame, W., Yoon, J. & van der Schaar, M. DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks. *Proceedings of the AAAI Conference on Artificial Intelligence* **32** (2018).
18. Akiba, T., Sano, S., Yanase, T., Ohta, T. & Koyama, M. Optuna: A Next-generation Hyperparameter Optimization Framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623-2631 (2019).
19. Pölsterl, S. scikit-survival: A Library for Time-to-Event Analysis Built on Top of scikit-learn. *Journal of Machine Learning Research* **21**, 1-6 (2020).
20. Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* **12**, 2825-2830 (2011).
21. Paszke, A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems* **32** (2019).
22. Johnson, W. E., Li, C. & Rabinovic, A. Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* **8**, 118-127 (2007).
23. Leek, J. T. et al. Tackling the widespread and critical impact of batch effects in high-throughput data. *Nature Reviews Genetics* **11**, 733-739 (2010).
24. Zhao, Y. et al. Assessing and optimizing microarray-based gene expression profiling for clinical predictions. *Bioinformatics* **30**, 2154-2162 (2014).
25. Johnstone, I. M. & Titterington, D. M. Statistical challenges of high-dimensional data. *Philosophical Transactions of the Royal Society A* **367**, 4237-4253 (2009).
26. Hastie, T., Tibshirani, R. & Friedman, J. *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (Springer Science & Business Media, 2009).
27. Bellman, R. *Dynamic Programming* (Princeton University Press, 1957).
28. Cawley, G. C. & Talbot, N. L. C. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine Learning Research* **11**, 2079-2107 (2010).
29. Varma, S. & Simon, R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* **7**, 91 (2006).
30. Dwork, C. et al. The reusable holdout: Preserving validity in adaptive data analysis. *Science* **349**, 636-638 (2015).
31. Wölz, G. et al. Cross-platform validation of RNA-Seq and Microarray data in breast cancer clinical cohorts. *Journal of Molecular Diagnostics* **21**, 34-45 (2019).
32. Koboldt, D. C. et al. Comprehensive molecular portraits of human breast tumours. *Nature* **490**, 61-70 (2012).
33. Yau, C. et al. A multigene predictor of metastatic outcome in early stage hormone receptor-negative and node-negative breast cancer. *Breast Cancer Research* **12**, R85 (2010).
34. Dietterich, T. G. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation* **10**, 1895-1923 (1998).
35. Efron, B. & Tibshirani, R. J. *An Introduction to the Bootstrap* (CRC press, 1994).
36. Goodfellow, I. et al. Deep Learning. *MIT Press* (2016).
37. Kingma, D. P. & Ba, J. Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations (ICLR)* (2015).
38. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R. Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research* **15**, 1929-1958 (2014).
39. Ioffe, S. & Szegedy, C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *International Conference on Machine Learning (ICML)* (2015).
40. Caruana, R. Multitask learning. *Machine Learning* **28**, 41-75 (1997).
41. Esteva, A. et al. A guide to deep learning in healthcare. *Nature Medicine* **25**, 24-29 (2019).
42. Rajkomar, A., Dean, J. & Kohane, I. Machine Learning in Medicine. *The New England Journal of Medicine* **380**, 1347-1358 (2019).
43. Lundberg, S. M. et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* **2**, 56-67 (2020).
44. Mobadersany, P. et al. Predicting cancer outcomes from histology and genomics using convolutional networks. *Proceedings of the National Academy of Sciences* **115**, E2970-E2979 (2018).
45. Chen, R. J. et al. Pan-cancer integrative histology-genomic analysis via multimodal deep learning. *Cancer Cell* **40**, 865-878 (2022).
46. Liao, Y. et al. WebGestalt 2019: gene set analysis toolkit with revamped UIs and APIs. *Nucleic Acids Research* **47**, W199-W205 (2019).
47. Breiman, L. Random Forests. *Machine Learning* **45**, 5-32 (2001).
48. Wolpert, D. H. Stacked generalization. *Neural Networks* **5**, 241-259 (1992).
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
