import numpy as np
import matplotlib.pyplot as plt

seed = 1
n_samples = 1000

# Initialize deterministic PRNG with seed = 1 and draw 1,000 uniform samples in [0, 1)
rng = np.random.default_rng(seed)
indices = np.arange(n_samples)
r = rng.random(n_samples)

# Save results to CSV
#results = np.column_stack((indices, r))
#np.savetxt("random_numbers.csv", results, delimiter=",", header="index,random_value", fmt=["%d", "%.6f"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# Panel 1: Sequence trace r_i vs. index i
axes[0].scatter(indices, r, s=12, alpha=0.65, color="#1f77b4", edgecolors="none")
axes[0].axhline(0.5, color="#d62728", ls="--", lw=1.2, label="Theoretical Mean ($0.5$)")
axes[0].set_xlim(0, n_samples)
axes[0].set_ylim(0, 1)
axes[0].set_xlabel("Iteration Index $i$")
axes[0].set_ylabel("Random Value $r_i$")
axes[0].set_title(f"Uniform Sequence Trace ($N = {n_samples}$, seed $= {seed}$)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Panel 2: Probability density histogram vs. U(0, 1)
bins = 20
axes[1].hist(r, bins=bins, density=True, color="#2ca02c", alpha=0.75, edgecolor="black",
             label="Sampled Density")
axes[1].axhline(1.0, color="#d62728", ls="--", lw=1.5, label="Ideal $U(0, 1)$ Density ($1.0$)")
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 1.45)
axes[1].set_xlabel("Value $r$")
axes[1].set_ylabel("Probability Density")
axes[1].set_title(f"Distribution Histogram ({bins} Bins)")
axes[1].legend(loc="upper right")
axes[1].grid(True, axis="y", alpha=0.3)

# Panel 3: Serial correlation / lag-1 scatter plot (r_{i+1} vs r_i)
axes[2].scatter(r[:-1], r[1:], s=14, alpha=0.6, color="#9467bd", edgecolors="none")
axes[2].set_xlim(0, 1)
axes[2].set_ylim(0, 1)
axes[2].set_aspect("equal", adjustable="box")
axes[2].set_xlabel(r"$r_i$")
axes[2].set_ylabel(r"$r_{i+1}$")
axes[2].set_title("Serial Independence Check ($r_{i+1}$ vs. $r_i$)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("random_number.png", dpi=150)
plt.show()
