# Supplementary Material

**Title:** Cross-Platform Breast Cancer Survival Prediction: The Impact of Unsupervised Cohort Harmonization on Deep Survival Architectures

## Supplementary Table S1: Complete 10-Seed Benchmark Results (Protocol A vs Protocol B)

*Note: This table expands upon Table 2 in the main text to present the individual seed-level Concordance Index (C-Index) metrics for the TCGA External Validation Cohort, detailing the variance observed across initializations.*

| Model | Seed | Protocol A (TCGA C-Index) | Protocol B (TCGA C-Index) |
|-------|------|---------------------------|---------------------------|
| DeepSurv | 42 | 0.4726 | 0.6700 |
| DeepSurv | 123 | 0.5064 | 0.6706 |
| DeepSurv | 777 | 0.5397 | 0.6561 |
| DeepSurv | 2023 | 0.4682 | 0.6698 |
| DeepSurv | 2024 | 0.4811 | 0.6521 |
| DeepSurv | 2025 | 0.5078 | 0.6701 |
| DeepSurv | 3407 | 0.5357 | 0.6599 |
| DeepSurv | 4000 | 0.4499 | 0.6742 |
| DeepSurv | 5000 | 0.4563 | 0.6720 |
| DeepSurv | 9999 | 0.4489 | 0.6741 |
| **DeepSurv Mean ± SD** | | **0.4867 ± 0.0360** | **0.6669 ± 0.0063** |

| FT-Transformer | 42 | 0.5284 | 0.6120 |
| FT-Transformer | 123 | 0.5190 | 0.5694 |
| FT-Transformer | 777 | 0.5791 | 0.6281 |
| FT-Transformer | 2023 | 0.4902 | 0.5600 |
| FT-Transformer | 2024 | 0.5211 | 0.5901 |
| FT-Transformer | 2025 | 0.5613 | 0.6188 |
| FT-Transformer | 3407 | 0.5841 | 0.6543 |
| FT-Transformer | 4000 | 0.5188 | 0.5776 |
| FT-Transformer | 5000 | 0.5662 | 0.6152 |
| FT-Transformer | 9999 | 0.5173 | 0.5727 |
| **FT-Transformer Mean ± SD** | | **0.5385 ± 0.0302** | **0.5998 ± 0.0302** |

| RSF | 42 | 0.6213 | 0.6621 |
| RSF | 123 | 0.5988 | 0.6702 |
| RSF | 777 | 0.6012 | 0.6644 |
| RSF | 2023 | 0.5721 | 0.6588 |
| RSF | 2024 | 0.6189 | 0.6711 |
| RSF | 2025 | 0.6241 | 0.6690 |
| RSF | 3407 | 0.6111 | 0.6622 |
| RSF | 4000 | 0.5994 | 0.6751 |
| RSF | 5000 | 0.6053 | 0.6630 |
| RSF | 9999 | 0.5925 | 0.6640 |
| **RSF Mean ± SD** | | **0.6045 ± 0.0157** | **0.6660 ± 0.0050** |


## Supplementary Note 1: Hyperparameter Configuration
The DeepSurv architecture was implemented using PyTorch with the following hyperparameter configuration derived via random search on the internal validation split:
- **Input Dimensions**: 264 (256 Genomic PCs + 8 Clinical Features)
- **Hidden Layers**: [128, 64]
- **Activation Function**: LeakyReLU
- **Dropout Rate**: 0.3
- **Batch Normalization**: Applied before activation
- **Optimizer**: Adam ($lr=0.001$, weight_decay=$0.0001$)
- **Batch Size**: 256
- **Epochs**: 40

The FT-Transformer architecture configuration:
- **Embedding Dimension**: 64
- **Transformer Blocks**: 3
- **Attention Heads**: 4
- **FFN Dropout**: 0.2
- **Attention Dropout**: 0.1
