import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

os.makedirs('manuscript/figures', exist_ok=True)

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

def draw_box(ax, x, y, width, height, text, facecolor, edgecolor):
    box = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1",
                                 facecolor=facecolor, edgecolor=edgecolor, lw=2)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=11, fontweight='bold')
    return (x + width/2, y, x + width/2, y + height, x, y + height/2, x + width, y + height/2)

def draw_arrow(ax, start_point, end_point, style="->", connection="arc3,rad=0.", color="black", ls='-'):
    ax.annotate("", xy=end_point, xytext=start_point,
                arrowprops=dict(arrowstyle=style, connectionstyle=connection, color=color, lw=2, ls=ls))

# Section Headers
ax.text(2.5, 9.5, "1. Discovery Phase", ha='center', fontsize=14, fontweight='bold', color='navy')
ax.text(7, 9.5, "2. Harmonization (Protocol B)", ha='center', fontsize=14, fontweight='bold', color='darkred')
ax.text(11.5, 9.5, "3. External Validation Phase", ha='center', fontsize=14, fontweight='bold', color='darkgreen')

# Draw Background panels
ax.add_patch(patches.Rectangle((0.5, 0.5), 4, 8.5, fill=True, color='#e6f2ff', alpha=0.5, zorder=0, lw=0))
ax.add_patch(patches.Rectangle((5.0, 0.5), 4, 8.5, fill=True, color='#ffe6e6', alpha=0.5, zorder=0, lw=0))
ax.add_patch(patches.Rectangle((9.5, 0.5), 4, 8.5, fill=True, color='#e6ffe6', alpha=0.5, zorder=0, lw=0))


# Phase 1: Discovery
b_metabric = draw_box(ax, 1, 8, 3, 0.8, "METABRIC Cohort\n(Microarray)", "#cce5ff", "#0066cc")
b_scale1 = draw_box(ax, 1, 6.5, 3, 0.8, "Pre-Split MinMax Scaling\n(Prevents Leakage)", "#e6f2ff", "#0066cc")
b_pca1 = draw_box(ax, 1, 5, 3, 0.8, "PCA:\nFit & Transform", "#e6f2ff", "#0066cc")
b_train = draw_box(ax, 1, 3.5, 3, 0.8, "Train DeepSurv & RSF\n(Survival Models)", "#cce5ff", "#0066cc")

draw_arrow(ax, (b_metabric[0], b_metabric[1]), (b_scale1[0], b_scale1[3]))
draw_arrow(ax, (b_scale1[0], b_scale1[1]), (b_pca1[0], b_pca1[3]))
draw_arrow(ax, (b_pca1[0], b_pca1[1]), (b_train[0], b_train[3]))

# Phase 2: Harmonization
b_scale2 = draw_box(ax, 5.5, 6.5, 3, 0.8, "Cohort-Specific Scaling\n(Aligns Modality Shift)", "#ffe6e6", "#cc0000")
b_pca2 = draw_box(ax, 5.5, 5, 3, 0.8, "Apply Fixed PCA Weights\n(Preserves Projections)", "#ffe6e6", "#cc0000")

# Dotted lines showing transfer of logic (Scale transfer removed for Protocol B)
draw_arrow(ax, (b_pca1[6], b_pca1[5]), (b_pca2[4], b_pca2[5]), style="->", connection="arc3,rad=0.", ls='--', color='black')
ax.text(4.75, 5.4, "Weights Transfer", rotation=90, va='center', ha='center', color='black', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', pad=2))

# Phase 3: External Validation
b_tcga = draw_box(ax, 10, 8, 3, 0.8, "TCGA Cohort\n(RNA-Sequencing)", "#ccffcc", "#009933")
b_eval = draw_box(ax, 10, 3.5, 3, 0.8, "Evaluate Predictions\n(C-Index & KM Plots)", "#e6ffe6", "#009933")

draw_arrow(ax, (b_tcga[4], b_tcga[5]), (b_scale2[6], b_scale2[7]), connection="arc3,rad=0.")
draw_arrow(ax, (b_scale2[0], b_scale2[1]), (b_pca2[0], b_pca2[3]))
draw_arrow(ax, (b_pca2[6], b_pca2[7]), (b_eval[2], b_eval[3]), connection="angle,angleA=0,angleB=-90,rad=0")

# Model Transfer Arrow
draw_arrow(ax, (b_train[6], b_train[5]), (b_eval[4], b_eval[5]), ls='--', color='black')
ax.text(7, 3.9, "Deploy Frozen Models", va='bottom', ha='center', color='black', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', pad=1))

plt.title("Figure 1: Deep Survival Pipeline with Protocol B Harmonization", fontsize=16, fontweight='bold', y=1.05)
plt.savefig('manuscript/figures/fig1_pipeline_architecture.png', dpi=300, bbox_inches='tight')
print("Saved manuscript/figures/fig1_pipeline_architecture.png")
