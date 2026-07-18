[Date]

Editor-in-Chief
Scientific Reports

**Subject:** Submission of Manuscript for Review

Dear Editor-in-Chief,

We are pleased to submit our manuscript titled, **"Cross-Platform Breast Cancer Survival Prediction: The Impact of Unsupervised Cohort Harmonization on Deep Survival Architectures,"** for consideration as an Original Article in *Scientific Reports*.

In the era of precision oncology, the integration of high-dimensional transcriptomic profiling with macroscopic clinical variables presents a formidable computational challenge. Specifically, deploying machine learning models trained on legacy microarray data (e.g., METABRIC) to external RNA-Sequencing cohorts (e.g., TCGA) routinely suffers from substantial performance degradation due to systemic distribution shifts.

In this study, we demonstrate that cross-cohort survival prediction depends heavily on the harmonization strategy employed, and that continuous survival formulations preserve transferable prognostic signals significantly better than binary recurrence prediction frameworks. We systematically evaluated classical (Random Survival Forest) and deep learning (DeepSurv, FT-Transformer) architectures under two distinct cross-modality scaling protocols. 

Our core methodological finding highlights that preprocessing decisions exert an effect size comparable to, or larger than, the choice of predictive model itself. We show that unsupervised cohort-specific standardization effectively bridges the Microarray-to-RNA-Seq distribution gap, restoring external predictive power (altering the Concordance Index by up to +0.18, compared to an architectural variance of <0.02). To ensure our findings are robust, our evaluation framework employs strict mathematical prevention of data leakage, 10-seed benchmarking, bootstrap confidence intervals, and thorough absolute probability calibration analyses.

We believe that our rigorous, externally validated methodological study provides a clear contribution regarding cohort harmonization and cross-modality generalization in computational oncology. The explicit framework we propose offers a strong foundation for deploying legacy genomic models onto modern sequencing infrastructure.

We confirm that this manuscript has not been published elsewhere and is not under consideration by another journal. All authors have approved the manuscript and agree with its submission to *Scientific Reports*.

Thank you for your time and consideration.

Sincerely,

[Author Name]
[Title/Affiliation]
[Contact Information]
