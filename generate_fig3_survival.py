import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('manuscript/figures', exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Panel A: Binary Recurrence (Flawed) ---
ax = axes[0]
patients = ['Patient 1\n(Relapse at 2 yrs)', 'Patient 2\n(Censored at 3 yrs)', 'Patient 3\n(Relapse at 10 yrs)', 'Patient 4\n(Censored at 12 yrs)']
times = [2, 3, 10, 12]
events = [1, 0, 1, 0]

for i in range(4):
    ax.hlines(y=i, xmin=0, xmax=times[i], color='gray', linestyle='-', lw=2)
    if events[i] == 1:
        ax.plot(times[i], i, 'ro', markersize=10, label='Relapse (Event)' if i==0 else "")
        ax.text(times[i]+0.5, i, 'Class: 1', va='center', color='red', fontweight='bold')
    else:
        ax.plot(times[i], i, 'bo', markersize=10, markerfacecolor='white', label='Censored' if i==1 else "")
        # Binary recurrence models often drop or misclassify early censored patients
        ax.text(times[i]+0.5, i, 'Class: 0\n(Or Dropped)', va='center', color='blue', fontweight='bold')

ax.set_yticks(range(4))
ax.set_yticklabels(patients)
ax.set_xlim(0, 15)
ax.set_xlabel('Years')
ax.set_title('A) Binary Recurrence Framing\n(Ignores Time & Censorship)', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(axis='x', linestyle='--', alpha=0.7)

# --- Panel B: Survival Analysis (Correct) ---
ax = axes[1]
for i in range(4):
    ax.hlines(y=i, xmin=0, xmax=times[i], color='gray', linestyle='-', lw=2)
    if events[i] == 1:
        ax.plot(times[i], i, 'ro', markersize=10, label='Relapse (Event)' if i==0 else "")
        ax.text(times[i]+0.5, i, f't={times[i]}, e=1', va='center', color='red', fontweight='bold')
    else:
        ax.plot(times[i], i, 'bo', markersize=10, markerfacecolor='white', label='Censored' if i==1 else "")
        ax.text(times[i]+0.5, i, f't={times[i]}, e=0', va='center', color='blue', fontweight='bold')

ax.set_yticks(range(4))
ax.set_yticklabels(patients)
ax.set_xlim(0, 15)
ax.set_xlabel('Years')
ax.set_title('B) Continuous Survival Framing\n(Models Time & Censorship)', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(axis='x', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('manuscript/figures/fig3_recurrence_vs_survival.png', dpi=300, bbox_inches='tight')
print("Saved manuscript/figures/fig3_recurrence_vs_survival.png")
