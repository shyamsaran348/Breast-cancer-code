import matplotlib.pyplot as plt
import numpy as np

# Data
factors = ['Maximum Observed\nHarmonization Impact\n(Protocol A → B)', 
           'Architecture Impact\n(RSF → DeepSurv)', 
           'Optimization Impact\n(Default → Tuned Externally)']
effects = [0.180, 0.001, -0.017]
colors = ['#2ca02c', '#1f77b4', '#d62728'] # Green (positive), Blue (neutral), Red (negative)

plt.figure(figsize=(10, 6))

# Create horizontal bars
y_pos = np.arange(len(factors))
bars = plt.barh(y_pos, effects, align='center', color=colors, height=0.6)

plt.yticks(y_pos, factors, fontsize=11, fontweight='bold')
plt.xlabel('Change in External Concordance Index (C-Index)', fontsize=12, fontweight='bold')
plt.title('Hierarchy of Generalization Factors', fontsize=14, fontweight='bold')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.axvline(0, color='black', linewidth=1.2)

# Add text labels on the bars
for bar in bars:
    width = bar.get_width()
    label_x_pos = width + 0.005 if width > 0 else width - 0.005
    ha = 'left' if width > 0 else 'right'
    plt.text(label_x_pos, bar.get_y() + bar.get_height()/2, 
             f'{width:+.3f}', ha=ha, va='center', fontsize=11, fontweight='bold',
             color=bar.get_facecolor())

plt.xlim(-0.05, 0.22)
plt.gca().invert_yaxis()  # top-to-bottom
plt.tight_layout()

plt.savefig('./figures/relative_impact.png', dpi=300, bbox_inches='tight')
print("Figure generated: ./figures/relative_impact.png")
