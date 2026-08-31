"""
Reconstructs Figure 10: Cauliflower Statistical Validation (Baseline vs Fused, 5 seeds)
directly from the already-known result values -- no retraining needed.

Paste this into a new cell in your current Kaggle notebook and run it.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# --- Known values from the 5-seed statistical validation run ---
SEEDS = [42, 123, 2024, 7, 99]
baseline_accs = [0.9679, 0.9626, 0.9626, 0.9519, 0.9626]
fused_accs = [0.9679, 0.9679, 0.9626, 0.9786, 0.9840]

baseline_mean, baseline_std = np.mean(baseline_accs), np.std(baseline_accs)
fused_mean, fused_std = np.mean(fused_accs), np.std(fused_accs)

print(f"Baseline: {baseline_mean:.4f} ± {baseline_std:.4f}")
print(f"Fused:    {fused_mean:.4f} ± {fused_std:.4f}")

OUT = "/kaggle/working/figures"
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 5))
positions = [1, 2]
means = [baseline_mean, fused_mean]
stds = [baseline_std, fused_std]
labels = ["Baseline\n(no fusion)", "Fused\nMulti-Task"]
colors = ["#1f77b4", "#ff7f0e"]

ax.bar(positions, means, yerr=stds, capsize=8, color=colors, alpha=0.85)
for pos, accs in zip(positions, [baseline_accs, fused_accs]):
    ax.scatter([pos]*len(accs), accs, color="black", zorder=3, s=30, alpha=0.7)

ax.set_xticks(positions)
ax.set_xticklabels(labels)
ax.set_ylabel("Test Accuracy")
ax.set_title(f"Cauliflower: Baseline vs. Fused\n(mean ± std over {len(SEEDS)} runs)")
plt.tight_layout()
plt.savefig(f"{OUT}/fig10_statistical_validation.png", dpi=200, bbox_inches="tight")
plt.show()

print(f"\n✅ Figure 10 saved to {OUT}/fig10_statistical_validation.png")
