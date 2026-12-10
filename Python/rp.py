import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
pi = 3.141593

# Simulation parameters matching C definitions
L = 200e-10     # Length of z domain (20 nm)
N = 100         # Generate N random candidate solutions
Nb = 4          # Number of sine basis functions
Nr = 10         # Number of fittest genomes retained for reproduction
Nz = 1000       # Number of z grid points
seed = 2        # Random number seed


def V(z):
    """Parabolic potential V(z) centered at z0 = L/2."""
    z0 = L / 2.0
    return (((z - z0) / 100e-10) ** 2) * 0.1 * e_0


def psi(z, k):
    """k-th infinite-box basis state (0-indexed: k=0 -> n=1)."""
    return np.sqrt(2.0 / L) * np.sin((k + 1) * pi * z / L)


def Psi(a, z):
    """Trial wavefunction Psi(z) = sum_{j=0}^{Nb-1} a_j * psi_j(z)."""
    return sum(a[j] * psi(z, j) for j in range(Nb))


def d2Psi(a, dz, z):
    """Central finite-difference 2nd derivative of Psi(z)."""
    return (Psi(a, z + dz) - 2.0 * Psi(a, z) + Psi(a, z - dz)) / (dz ** 2)


def Energy(a):
    """Rayleigh quotient fitness <Psi|H|Psi> / <Psi|Psi> in Joules."""
    dz = L / Nz
    z_grid = np.arange(Nz) * dz
    psi_vals = Psi(a, z_grid)
    h_psi = -(hbar ** 2 / (2.0 * m)) * d2Psi(a, dz, z_grid) + V(z_grid) * psi_vals
    top = np.sum(psi_vals * h_psi)
    bot = np.sum(psi_vals * psi_vals)
    return top / bot


# 1. Generate N random genomes in [-1, 1]^Nb with deterministic seed = 2
rng = np.random.default_rng(seed)
population_genes = rng.uniform(-1.0, 1.0, size=(N, Nb))
population_energies_meV = np.array([Energy(a) / (1e-3 * e_0) for a in population_genes])

# 2. Rank and select the Nr fittest (lowest-energy) genomes
sorted_idx = np.argsort(population_energies_meV)
fittest_idx = sorted_idx[:Nr]
fittest_genes = population_genes[fittest_idx]
fittest_E_meV = population_energies_meV[fittest_idx]

# Exact analytical ground state: E_0 = 1/2 * hbar * omega
omega = np.sqrt(2.0 * 0.1 * e_0 / (m * (100e-10) ** 2))
E0_exact_meV = (0.5 * hbar * omega) / (1e-3 * e_0)

print(f"Top {Nr} Fittest Genomes (seed = {seed}):")
for rank, (E_val, genes) in enumerate(zip(fittest_E_meV, fittest_genes), start=1):
    gene_str = " ".join(f"{g:+.6f}" for g in genes)
    print(f"Rank {rank:2d}: E = {E_val:8.4f} meV | genes = [{gene_str}]")

# 3. Save the Nr fittest genomes to CSV
ranks = np.arange(1, Nr + 1).reshape(-1, 1)
csv_data = np.hstack((ranks, fittest_E_meV.reshape(-1, 1), fittest_genes))
header_cols = "rank,E_meV," + ",".join(f"a{j}" for j in range(Nb))
fmt_cols = ["%d", "%.6f"] + ["%.6f"] * Nb

#np.savetxt("fittest_genomes.csv", csv_data, delimiter=",", header=header_cols, fmt=fmt_cols, comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Population energy distribution highlighting the Nr fittest elites
all_sorted_E = population_energies_meV[sorted_idx]
axes[0].scatter(np.arange(Nr, N), all_sorted_E[Nr:], s=22, alpha=0.55, color="#7f7f7f",
                label=f"Discarded ($N - N_r = {N - Nr}$)")
axes[0].scatter(np.arange(Nr), fittest_E_meV, s=55, color="#d62728", zorder=5, edgecolor="black",
                label=f"Fittest Elites ($N_r = {Nr}$)")
axes[0].axhline(E0_exact_meV, color="#2ca02c", ls="--", lw=1.5,
                label=f"Exact Ground State $E_0 = {E0_exact_meV:.2f}$ meV")
axes[0].set_xlim(-2, N)
axes[0].set_xlabel("Sorted Population Rank (0 = Fittest)")
axes[0].set_ylabel("Expectation Energy $\\langle E \\rangle$ (meV)")
axes[0].set_title(f"Elite Selection Pool (Top {Nr} of {N} Genomes)")
axes[0].legend(loc="upper left", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: Wavefunctions of the top 4 fittest genomes vs. exact ground state
z_fine = np.linspace(0, L, 500)
V_fine_meV = V(z_fine) / (1e-3 * e_0)
axes[1].plot(z_fine * 1e9, V_fine_meV, color="black", lw=2, label="Potential $V(z)$")

z0 = L / 2.0
wf_exact = np.exp(-m * omega * ((z_fine - z0) ** 2) / (2.0 * hbar))
wf_exact_norm = wf_exact / np.max(np.abs(wf_exact))
axes[1].plot(z_fine * 1e9, wf_exact_norm * 18 + E0_exact_meV, "--", color="#2ca02c", lw=2,
             label=f"Exact Ground ($E_0 = {E0_exact_meV:.2f}$ meV)")

colors_elite = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd"]
for idx in range(min(4, Nr)):
    wf = Psi(fittest_genes[idx], z_fine)
    if wf[np.argmax(np.abs(wf))] < 0:
        wf = -wf
    wf_norm = wf / np.max(np.abs(wf))
    E_val = fittest_E_meV[idx]
    axes[1].plot(z_fine * 1e9, wf_norm * 18 + E_val, color=colors_elite[idx], lw=1.5,
                 label=f"Rank {idx+1}: $E = {E_val:.2f}$ meV")
    axes[1].axhline(E_val, color=colors_elite[idx], lw=0.5, ls=":")

axes[1].set_xlim(0, 20)
axes[1].set_ylim(0, max(fittest_E_meV[:4]) + 35)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\Psi(z)$")
axes[1].set_title("Top 4 Fittest Genomes vs. Exact Ground State")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(True, alpha=0.3)

# Panel 3: Stacked normalized basis weights |a_j|^2 / sum(|a_k|^2) across the Nr elites
norm_weights = (fittest_genes ** 2) / np.sum(fittest_genes ** 2, axis=1, keepdims=True)
rank_labels = [f"#{r}" for r in range(1, Nr + 1)]
bottom_stack = np.zeros(Nr)
basis_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

for j in range(Nb):
    parity = "even parity" if (j + 1) % 2 == 1 else "odd parity"
    axes[2].bar(rank_labels, norm_weights[:, j], bottom=bottom_stack, color=basis_colors[j],
                edgecolor="black", width=0.65, label=f"$a_{j}$ ($n={j+1}$, {parity})")
    bottom_stack += norm_weights[:, j]

axes[2].set_ylim(0, 1.05)
axes[2].set_xlabel("Elite Genome Rank")
axes[2].set_ylabel("Normalized Basis Weight $|a_j|^2 / \\sum |a_k|^2$")
axes[2].set_title(f"Gene Composition of Top {Nr} Genomes")
axes[2].legend(loc="lower right", fontsize=8)
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
#plt.savefig("fittest_genomes.png", dpi=150)
plt.show()