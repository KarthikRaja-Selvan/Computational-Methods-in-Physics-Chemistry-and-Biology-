import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
pi = 3.141593

# Genetic Algorithm & domain parameters matching C definitions
L = 200e-10     # Length of z domain (20 nm)
N = 100         # Number of genomes in a generation
Nb = 6          # Number of sine basis functions
Ng = 4          # Number of generations
Nr = 10         # Number allowed to reproduce (Nr < N)
Nz = 1000       # Number of z grid points
seed = 1        # Random number seed


def V(z):
    """Parabolic harmonic oscillator potential V(z) centered at z0 = L/2."""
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
    """Rayleigh quotient expectation value <Psi|H|Psi> / <Psi|Psi> in Joules."""
    dz = L / Nz
    z_grid = np.arange(Nz) * dz
    psi_vals = Psi(a, z_grid)
    h_psi = -(hbar ** 2 / (2.0 * m)) * d2Psi(a, dz, z_grid) + V(z_grid) * psi_vals
    top = np.sum(psi_vals * h_psi)
    bot = np.sum(psi_vals * psi_vals)
    return top / bot


def mate(mother_genes, father_genes, rng):
    """Uniform crossover: each gene inherited with 50% probability from each parent."""
    mask = rng.random(Nb) < 0.5
    return np.where(mask, mother_genes, father_genes)


def update_fittest(candidates_genes, candidates_E, fittest_genes, fittest_E):
    """Maintain cumulative top-Nr lowest-energy genomes in ascending order."""
    combined_genes = np.vstack((fittest_genes, candidates_genes))
    combined_E = np.concatenate((fittest_E, candidates_E))
    order_idx = np.argsort(combined_E)[:Nr]
    return combined_genes[order_idx], combined_E[order_idx]


# --- Run Genetic Algorithm ---
rng = np.random.default_rng(seed)

# Generation 0: N random initial genomes in [-1, 1]^Nb
init_genes = rng.uniform(-1.0, 1.0, size=(N, Nb))
init_E = np.array([Energy(a) for a in init_genes])

order_0 = np.argsort(init_E)[:Nr]
fittest_genes = init_genes[order_0]
fittest_E = init_E[order_0]

# Track history for generations 0..Ng
history_gen = [0]
history_best_E_meV = [fittest_E[0] / (1e-3 * e_0)]
history_elite_mean_meV = [np.mean(fittest_E) / (1e-3 * e_0)]
history_best_genes = [fittest_genes[0].copy()]

#print(f"Gen 0: Best E = {history_best_E_meV[-1]:8.4f} meV | genes = {np.round(fittest_genes[0], 4)}")

for ig in range(Ng):
    children_genes = []
    # Monogamous pairing: pair ir with (Nr - ir - 1), producing (2 * N / Nr) children each
    for ir in range(Nr // 2):
        mother = fittest_genes[ir]
        father = fittest_genes[Nr - ir - 1]
        for _ in range(2 * N // Nr):
            children_genes.append(mate(mother, father, rng))

    children_genes = np.array(children_genes)
    children_E = np.array([Energy(a) for a in children_genes])

    # Cumulative elitist retention across generations
    fittest_genes, fittest_E = update_fittest(children_genes, children_E, fittest_genes, fittest_E)

    history_gen.append(ig + 1)
    history_best_E_meV.append(fittest_E[0] / (1e-3 * e_0))
    history_elite_mean_meV.append(np.mean(fittest_E) / (1e-3 * e_0))
    history_best_genes.append(fittest_genes[0].copy())

    #print(f"Gen {ig + 1}: Best E = {history_best_E_meV[-1]:8.4f} meV | genes = {np.round(fittest_genes[0], 4)}")

# Save generational evolution to CSV
csv_rows = np.column_stack((history_gen, history_best_E_meV, np.array(history_best_genes)))
header_cols = "generation,E_meV," + ",".join(f"a{j}" for j in range(Nb))
fmt_cols = ["%d", "%.6f"] + ["%.6f"] * Nb

#np.savetxt("ga_fittest_evolution.csv", csv_rows, delimiter=",", header=header_cols, fmt=fmt_cols, comments="")

# --- Visualization ---
omega = np.sqrt(2.0 * 0.1 * e_0 / (m * (100e-10) ** 2))
E0_exact_meV = (0.5 * hbar * omega) / (1e-3 * e_0)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Fitness convergence across generations (Best vs. Top-Nr Elite Mean)
axes[0].plot(history_gen, history_best_E_meV, "o-", color="#d62728", lw=2, markersize=7,
             label="Fittest Genome $E_{\\mathrm{best}}$")
axes[0].plot(history_gen, history_elite_mean_meV, "s--", color="#1f77b4", lw=1.6, markersize=6,
             label=f"Top-{Nr} Elite Pool Mean")
axes[0].axhline(E0_exact_meV, color="#2ca02c", ls=":", lw=1.6,
                label=f"Exact Ground State $E_0 = {E0_exact_meV:.2f}$ meV")
axes[0].set_xticks(history_gen)
axes[0].set_xlabel("Generation $i_g$")
axes[0].set_ylabel("Expectation Energy $\\langle E \\rangle$ (meV)")
axes[0].set_title("Genetic Algorithm Fitness Convergence")
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: Wavefunction evolution from Generation 0 to Generation Ng inside parabolic well
z_fine = np.linspace(0, L, 500)
V_fine_meV = V(z_fine) / (1e-3 * e_0)
axes[1].plot(z_fine * 1e9, V_fine_meV, color="black", lw=2, label="Potential $V(z)$")

z0 = L / 2.0
wf_exact = np.exp(-m * omega * ((z_fine - z0) ** 2) / (2.0 * hbar))
wf_exact_norm = wf_exact / np.max(np.abs(wf_exact))
axes[1].plot(z_fine * 1e9, wf_exact_norm * 18 + E0_exact_meV, "--", color="#2ca02c", lw=2,
             label=f"Exact Ground ($E_0 = {E0_exact_meV:.2f}$ meV)")

cmap = plt.cm.plasma(np.linspace(0.15, 0.85, len(history_gen)))
for idx, (gen, E_val, genes) in enumerate(zip(history_gen, history_best_E_meV, history_best_genes)):
    wf = Psi(genes, z_fine)
    if wf[np.argmax(np.abs(wf))] < 0:
        wf = -wf
    wf_norm = wf / np.max(np.abs(wf))
    axes[1].plot(z_fine * 1e9, wf_norm * 18 + E_val, color=cmap[idx], lw=1.6,
                 label=f"Gen {gen}: $E = {E_val:.2f}$ meV")
    axes[1].axhline(E_val, color=cmap[idx], lw=0.5, ls=":")

axes[1].set_xlim(0, 20)
axes[1].set_ylim(0, max(history_best_E_meV) + 35)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\Psi(z)$")
axes[1].set_title("Wavefunction Evolution Across Generations")
axes[1].legend(loc="upper right", fontsize=8)
axes[1].grid(True, alpha=0.3)

# Panel 3: Normalized gene composition |a_j|^2 / sum(|a_k|^2) of fittest genome per generation
best_genes_arr = np.array(history_best_genes)
norm_weights = (best_genes_arr ** 2) / np.sum(best_genes_arr ** 2, axis=1, keepdims=True)
gen_labels = [f"Gen {g}" for g in history_gen]
bottom_stack = np.zeros(len(history_gen))
basis_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]

for j in range(Nb):
    axes[2].bar(gen_labels, norm_weights[:, j], bottom=bottom_stack, color=basis_colors[j],
                edgecolor="black", width=0.55, label=f"$a_{j}$ ($n={j+1}$)")
    bottom_stack += norm_weights[:, j]

axes[2].set_ylim(0, 1.05)
axes[2].set_xlabel("Generation")
axes[2].set_ylabel("Normalized Basis Weight $|a_j|^2 / \\sum |a_k|^2$")
axes[2].set_title("Fittest Genome Basis Composition")
axes[2].legend(loc="lower right", ncol=2, fontsize=8)
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
#plt.savefig("ga_fittest_evolution.png", dpi=150)
plt.show()
