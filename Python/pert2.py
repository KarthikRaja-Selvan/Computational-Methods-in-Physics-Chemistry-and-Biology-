import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
e_0 = 1.602189e-19
hbar = 1.05459e-34
m = 9.109534e-31
pi = 3.141592

# Quantum well and perturbation parameters
L = 100e-10          # Quantum well width (10 nm = 100 Å)
dz = L / 100         # Spatial step width
i = 1                # Target state (ground state n = 1)
upper_state = 10     # Highest state in perturbation sum


def E(L, j):
    """Unperturbed infinite-well energy of the j-th state (in Joules)."""
    return hbar**2 * pi**2 * j**2 / (2 * m * L**2)


def Hprime(z):
    """Linear electric field perturbation e * F * (z - z0) with F = 50 kV/cm = 5e6 V/m."""
    return e_0 * 50 * 1e3 * 100 * (z - 50e-10)


# Spatial grid replicating C loop: z in [0, L)
z_vals = np.arange(0, L, dz)
psi_i = np.sqrt(2 / L) * np.sin(pi * i * z_vals / L)

# Second-order perturbation summation over states j = 2..upper_state
states_j = np.arange(2, upper_state + 1)
matrix_elements_eV = []
individual_shifts_meV = []
cumulative_shifts_meV = []

sum_state = 0.0
for j in states_j:
    psi_j = np.sqrt(2 / L) * np.sin(pi * j * z_vals / L)
    # Matrix element <psi_j | H' | psi_i> via rectangular integration
    H_ji = np.sum(psi_j * Hprime(z_vals) * psi_i * dz)
    delta_E_j = -(H_ji**2) / (E(L, j) - E(L, i))
    sum_state += delta_E_j

    matrix_elements_eV.append(H_ji / e_0)
    individual_shifts_meV.append((delta_E_j / e_0) * 1e3)
    cumulative_shifts_meV.append((sum_state / e_0) * 1e3)
    #print(f"Incl. {j:2d} states  Delta_E = {sum_state / e_0:.6f} eV ({(sum_state / e_0) * 1e3:.4f} meV)")

# Save results to CSV
#results = np.column_stack((states_j, np.array(cumulative_shifts_meV) * 1e-3))
#np.savetxt("perturbation_results.csv", results, delimiter=",", header="upper_state_j,Delta_E_eV", fmt=["%d", "%.8e"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Cumulative second-order energy shift convergence
axes[0].plot(states_j, cumulative_shifts_meV, "o-", color="#1f77b4", lw=2, markersize=6,
             label=r"Cumulative $\Delta E_1^{(2)}$")
axes[0].axhline(cumulative_shifts_meV[-1], color="#d62728", ls="--", lw=1,
                label=f"Converged: {cumulative_shifts_meV[-1]:.3f} meV")
axes[0].set_xticks(states_j)
axes[0].set_xlabel("Highest Included State $j$")
axes[0].set_ylabel(r"Energy Shift $\Delta E_1^{(2)}$ (meV)")
axes[0].set_title("Convergence of 2nd-Order Stark Shift")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Panel 2: Dipole selection rules via matrix elements <psi_j | H' | psi_1>
colors = ["#2ca02c" if j % 2 == 0 else "#7f7f7f" for j in states_j]
axes[1].bar(states_j, np.abs(matrix_elements_eV) * 1e3, color=colors, alpha=0.85, edgecolor="black")
axes[1].set_xticks(states_j)
axes[1].set_xlabel("Coupled State $j$")
axes[1].set_ylabel(r"$|\langle \psi_j | H' | \psi_1 \rangle|$ (meV)")
axes[1].set_title("Parity Selection Rules ($j$ even vs. odd)")
# Custom legend for parity
from matplotlib.patches import Patch
axes[1].legend(handles=[
    Patch(facecolor="#2ca02c", edgecolor="black", label=r"Even $j$ (Allowed, $\Delta n$ odd)"),
    Patch(facecolor="#7f7f7f", edgecolor="black", label=r"Odd $j$ (Forbidden, $\approx 0$)")
], loc="upper right")
axes[1].grid(True, axis="y", alpha=0.3)

# Panel 3: Tilted potential well and 1st-order perturbed ground state wavefunction
z_fine = np.linspace(0, L, 400)
V_pert_meV = (Hprime(z_fine) / e_0) * 1e3
E1_meV = (E(L, 1) / e_0) * 1e3

# First-order corrected wavefunction: psi_1^(1) = psi_1 + sum_{j!=1} (H_j1 / (E1 - Ej)) psi_j
psi1_unpert = np.sqrt(2 / L) * np.sin(pi * 1 * z_fine / L)
psi1_pert = psi1_unpert.copy()
for j, H_ji_ev in zip(states_j, matrix_elements_eV):
    coeff = (H_ji_ev * e_0) / (E(L, 1) - E(L, j))
    psi_j_fine = np.sqrt(2 / L) * np.sin(pi * j * z_fine / L)
    psi1_pert += coeff * psi_j_fine

# Normalize perturbed wavefunction for comparison
psi1_pert /= np.sqrt(np.trapezoid(psi1_pert**2, z_fine))

ax3_twin = axes[2].twinx()
axes[2].plot(z_fine * 1e9, V_pert_meV, "k--", lw=1.5, label=r"Perturbation $H'(z)$ (meV)")
ax3_twin.plot(z_fine * 1e9, psi1_unpert * 1e-4, color="#7f7f7f", lw=1.8, ls=":", label=r"Unperturbed $\psi_1^{(0)}$")
ax3_twin.plot(z_fine * 1e9, psi1_pert * 1e-4, color="#d62728", lw=2, label=r"Perturbed $\psi_1^{(0)} + \psi_1^{(1)}$")

axes[2].set_xlim(0, 10)
axes[2].set_xlabel("Position $z$ (nm)")
axes[2].set_ylabel("Perturbation Potential $H'(z)$ (meV)", color="black")
ax3_twin.set_ylabel(r"Wavefunction $\psi(z)$ ($10^4\ \mathrm{m}^{-1/2}$)", color="#d62728")
axes[2].set_title("Quantum-Confined Stark Polarization ($F = 50$ kV/cm)")

lines1, labels1 = axes[2].get_legend_handles_labels()
lines2, labels2 = ax3_twin.get_legend_handles_labels()
axes[2].legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("Second-order_correction.png", dpi=150)
plt.show()
