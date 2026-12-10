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
Nz = 1000       # Number of z grid points
seed = 1        # Random number seed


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
    """Rayleigh quotient expectation value <Psi|H|Psi> / <Psi|Psi> in Joules."""
    dz = L / Nz
    z_grid = np.arange(Nz) * dz
    psi_vals = Psi(a, z_grid)
    h_psi = -(hbar ** 2 / (2.0 * m)) * d2Psi(a, dz, z_grid) + V(z_grid) * psi_vals
    top = np.sum(psi_vals * h_psi)
    bot = np.sum(psi_vals * psi_vals)
    return top / bot


# Generate N random candidate solutions in [-1, 1]^Nb with deterministic seed
rng = np.random.default_rng(seed)
A_candidates = rng.uniform(-1.0, 1.0, size=(N, Nb))
energies_meV = np.array([Energy(a) / (1e-3 * e_0) for a in A_candidates])

# Identify the lowest-energy (highest-fitness) candidate
best_idx = int(np.argmin(energies_meV))
best_a = A_candidates[best_idx]
best_E_meV = energies_meV[best_idx]
running_min_meV = np.minimum.accumulate(energies_meV)

# Exact analytical harmonic oscillator ground-state energy: E_0 = 1/2 * hbar * omega
omega = np.sqrt(2.0 * 0.1 * e_0 / (m * (100e-10) ** 2))
E0_exact_meV = (0.5 * hbar * omega) / (1e-3 * e_0)

print(f"Best Random Candidate: index = {best_idx}, E = {best_E_meV:.4f} meV")
print(f"Best Genes (a0..a3):   {np.round(best_a, 4)}")
print(f"Analytical Ground E0:  {E0_exact_meV:.4f} meV")

# Save results to CSV
#indices = np.arange(N).reshape(-1, 1)
#csv_data = np.hstack((indices, A_candidates, energies_meV.reshape(-1, 1)))
#np.savetxt("random_search_energies.csv", csv_data, delimiter=",", header="solution_index,a0,a1,a2,a3,E_meV", fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Random search energy scatter + running minimum envelope
axes[0].scatter(np.arange(N), energies_meV, s=22, alpha=0.65, color="#1f77b4", label="Random Candidates")
axes[0].plot(np.arange(N), running_min_meV, color="#d62728", lw=2, label="Running Best (Minimum)")
axes[0].axhline(E0_exact_meV, color="#2ca02c", ls="--", lw=1.5,
                label=f"Exact Ground State $E_0 = {E0_exact_meV:.2f}$ meV")
axes[0].scatter([best_idx], [best_E_meV], color="#d62728", s=75, zorder=5, edgecolor="black")
axes[0].set_xlim(0, N - 1)
axes[0].set_xlabel("Candidate Solution Index $i_N$")
axes[0].set_ylabel("Expectation Energy $\\langle E \\rangle$ (meV)")
axes[0].set_title(f"Monte Carlo / GA Random Search ($N = {N}$)")
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: Best trial wavefunction vs. exact Gaussian ground state in parabolic well
z_fine = np.linspace(0, L, 500)
V_fine_meV = V(z_fine) / (1e-3 * e_0)

wf_best = Psi(best_a, z_fine)
if wf_best[np.argmax(np.abs(wf_best))] < 0:
    wf_best = -wf_best
wf_best_norm = wf_best / np.max(np.abs(wf_best))

# Exact ground state Gaussian: psi_0(z) ~ exp(-m * omega * (z - z0)^2 / (2 * hbar))
z0 = L / 2.0
wf_exact = np.exp(-m * omega * ((z_fine - z0) ** 2) / (2.0 * hbar))
wf_exact_norm = wf_exact / np.max(np.abs(wf_exact))

axes[1].plot(z_fine * 1e9, V_fine_meV, color="black", lw=2, label="Potential $V(z)$")
axes[1].plot(z_fine * 1e9, wf_best_norm * 20 + best_E_meV, color="#d62728", lw=2,
             label=f"Best Trial ($E = {best_E_meV:.2f}$ meV)")
axes[1].plot(z_fine * 1e9, wf_exact_norm * 20 + E0_exact_meV, "--", color="#2ca02c", lw=1.8,
             label=f"Exact Ground ($E_0 = {E0_exact_meV:.2f}$ meV)")
axes[1].axhline(best_E_meV, color="#d62728", lw=0.6, ls=":")
axes[1].axhline(E0_exact_meV, color="#2ca02c", lw=0.6, ls=":")
axes[1].set_xlim(0, 20)
axes[1].set_ylim(0, 105)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\Psi(z)$")
axes[1].set_title("Best Random Trial vs. Exact Ground State")
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Normalized basis weights |c_j|^2 of the best candidate vs. true ground state
weights_best = (best_a ** 2) / np.sum(best_a ** 2)
# Project exact ground state onto the 4 sine basis functions
dz_proj = L / 2000
z_proj = np.linspace(0, L, 2000)
wf_exact_proj = np.exp(-m * omega * ((z_proj - z0) ** 2) / (2.0 * hbar))
wf_exact_proj /= np.sqrt(np.trapezoid(wf_exact_proj ** 2, z_proj))
c_exact = np.array([np.trapezoid(psi(z_proj, j) * wf_exact_proj, z_proj) for j in range(Nb)])
weights_exact = c_exact ** 2

x_basis = np.arange(1, Nb + 1)
width = 0.35
axes[2].bar(x_basis - width / 2, weights_best, width, color="#d62728", edgecolor="black",
            label=f"Best Candidate (#{best_idx})")
axes[2].bar(x_basis + width / 2, weights_exact, width, color="#2ca02c", edgecolor="black",
            label="Exact Ground State Projection")
axes[2].set_xticks(x_basis)
axes[2].set_xticklabels([f"$j={k}$ ($n={k}$)" for k in x_basis])
axes[2].set_ylim(0, 1.08)
axes[2].set_xlabel("Sine Basis State $n$")
axes[2].set_ylabel("Normalized Probability Weight $|c_n|^2$")
axes[2].set_title("Basis Expansion Composition")
axes[2].legend(loc="upper right", fontsize=8.5)
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
#plt.savefig("random_search_energies.png", dpi=150)
plt.show()