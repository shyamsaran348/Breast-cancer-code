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
