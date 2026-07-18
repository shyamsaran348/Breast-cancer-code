import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import os

os.makedirs('manuscript/figures', exist_ok=True)

x = np.linspace(-5, 15, 1000)

# Simulating distributions
# METABRIC: Microarray, mean=2, std=1.5
# TCGA Raw: RNA-Seq, mean=8, std=2.5

metabric_mean, metabric_std = 2.0, 1.5
tcga_raw_mean, tcga_raw_std = 8.0, 2.5

metabric_dist = stats.norm.pdf(x, metabric_mean, metabric_std)
tcga_raw_dist = stats.norm.pdf(x, tcga_raw_mean, tcga_raw_std)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# --- Panel 1: Raw Unscaled Data ---
ax = axes[0]
ax.plot(x, metabric_dist, 'b-', lw=3, label='METABRIC (Microarray)')
ax.plot(x, tcga_raw_dist, 'r-', lw=3, label='TCGA (RNA-Seq)')
ax.fill_between(x, metabric_dist, alpha=0.2, color='blue')
ax.fill_between(x, tcga_raw_dist, alpha=0.2, color='red')
ax.set_title('1. Raw Gene Expression\n(Massive Batch Effect)', fontsize=14, fontweight='bold')
ax.set_xlabel('Expression Value')
ax.set_yticks([])
ax.legend()

# --- Panel 2: Protocol A (Direct Transfer) ---
# TCGA scaled using METABRIC mean/std
tcga_proto_a_mean = (tcga_raw_mean - metabric_mean) / metabric_std
tcga_proto_a_std = tcga_raw_std / metabric_std
metabric_scaled = stats.norm.pdf(x, 0, 1)
tcga_proto_a_dist = stats.norm.pdf(x, tcga_proto_a_mean, tcga_proto_a_std)

ax = axes[1]
ax.plot(x, metabric_scaled, 'b-', lw=3, label='METABRIC (Standardized)')
ax.plot(x, tcga_proto_a_dist, 'r--', lw=3, label='TCGA (Scaled via METABRIC)')
ax.fill_between(x, metabric_scaled, alpha=0.2, color='blue')
ax.fill_between(x, tcga_proto_a_dist, alpha=0.2, color='red')
ax.set_title('2. Protocol A: Direct Transfer\n(Misaligned Distributions)', fontsize=14, fontweight='bold')
ax.set_xlabel('Standardized Value')
ax.set_yticks([])
ax.legend()

# --- Panel 3: Protocol B (Cohort-Specific) ---
# TCGA scaled using its OWN mean/std
tcga_proto_b_dist = stats.norm.pdf(x, 0, 1)

ax = axes[2]
ax.plot(x, metabric_scaled, 'b-', lw=3, label='METABRIC (Standardized)')
ax.plot(x, tcga_proto_b_dist, 'g-', lw=3, label='TCGA (Scaled via TCGA)')
ax.fill_between(x, metabric_scaled, alpha=0.2, color='blue')
ax.fill_between(x, tcga_proto_b_dist, alpha=0.4, color='green')
ax.set_title('3. Protocol B: Cohort-Specific\n(Aligned Distributions)', fontsize=14, fontweight='bold')
ax.set_xlabel('Standardized Value')
ax.set_yticks([])
ax.legend()

plt.tight_layout()
plt.savefig('manuscript/figures/fig2_protocols.png', dpi=300, bbox_inches='tight')
print("Saved manuscript/figures/fig2_protocols.png")
