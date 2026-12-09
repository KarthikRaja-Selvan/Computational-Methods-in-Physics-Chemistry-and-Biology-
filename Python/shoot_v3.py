import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19

# Grid and potential parameters
dE = 0.01e-3 * e_0
dz = 0.2e-10
z_cutoff = 60e-10     # Integration upper limit in C loop (6 nm)
z_pot_scale = 100e-10 # Potential width parameter (10 nm)

# Replicate C grids: E in [0, e_0), z in [dz, 60e-10)
E_vals = np.arange(0.0, e_0, dE)
z_vals = np.arange(dz, z_cutoff, dz)
E_meV = E_vals / (1e-3 * e_0)

# Vectorized shooting integration across all energies simultaneously
psi0 = np.zeros_like(E_vals)
psi1 = np.ones_like(E_vals)
prefactor = 2 * m * (dz / hbar) ** 2

for z in z_vals:
    V_z = e_0 * (z / z_pot_scale) ** 2
    psi2 = (prefactor * (V_z - E_vals) + 2) * psi1 - psi0
    psi0, psi1 = psi1, psi2

Y_final = psi2

# Detect sign changes (Y1 * Y2 < 0) and apply exact linear interpolation
sign_idx = np.where(Y_final[:-1] * Y_final[1:] < 0)[0]
Y1 = Y_final[sign_idx]
Y2 = Y_final[sign_idx + 1]
E_upper = E_vals[sign_idx + 1]

E_soln = np.abs(Y1) * dE / (np.abs(Y1) + np.abs(Y2)) + E_upper - dE
E_soln_meV = E_soln / (1e-3 * e_0)


def compute_wavefunction(E_joules):
    """Evaluate psi(z) from z = 0 to z_cutoff for a single energy E."""
    p0, p1 = 0.0, 1.0
    z_list = [0.0]
    psi_list = [p0]
    for z in z_vals:
        z_list.append(z)
        psi_list.append(p1)
        V_z = e_0 * (z / z_pot_scale) ** 2
        p2 = (prefactor * (V_z - E_joules) + 2) * p1 - p0
        p0, p1 = p1, p2
    return np.array(z_list), np.array(psi_list)


# Save eigenvalues and wavefunctions to CSV files
#eig_data = np.column_stack((np.arange(1, len(E_soln_meV) + 1), E_soln_meV))
#np.savetxt("eigenvalues.csv", eig_data, delimiter=",", header="state_index,E_meV", fmt=["%d", "%.6f"], comments="")

wf_rows = []
for idx, (E_j, E_m) in enumerate(zip(E_soln, E_soln_meV), start=1):
    z_arr, psi_arr = compute_wavefunction(E_j)
    state_col = np.full_like(z_arr, idx)
    energy_col = np.full_like(z_arr, E_m)
    wf_rows.append(np.column_stack((state_col, energy_col, z_arr, psi_arr)))

#np.savetxt("wavefunctions.csv", np.vstack(wf_rows), delimiter=",", header="state_index,E_meV,z_m,psi", fmt=["%d", "%.6f", "%.6e", "%.6f"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Shooting curve psi(z_cutoff) vs Energy
axes[0].plot(E_meV, Y_final, color="#1f77b4", lw=1.2, label=r"$\psi(6\text{ nm}, E)$")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].scatter(E_soln_meV, np.zeros_like(E_soln_meV), color="#d62728", zorder=5,
                label=f"Eigenvalues ({len(E_soln_meV)} states)")
axes[0].set_yscale("symlog", linthresh=1e2)
axes[0].set_xlabel("Energy $E$ (meV)")
axes[0].set_ylabel(r"$\psi(6\text{ nm})$ (symlog scale)")
axes[0].set_title("Shooting Curve & Zero-Crossings")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Panel 2: Parabolic potential well & first 5 eigenfunctions inside [0, 6 nm]
z_full = np.linspace(0, z_cutoff, 300)
V_meV = (e_0 * (z_full / z_pot_scale) ** 2) / (1e-3 * e_0)
axes[1].plot(z_full * 1e9, V_meV, color="black", lw=2, label="Potential $V(z)$")
axes[1].axvline(z_cutoff * 1e9, color="#d62728", lw=1.2, ls="--", label="Hard Cutoff ($z = 6$ nm)")

for idx, (E_j, E_m) in enumerate(zip(E_soln[:5], E_soln_meV[:5])):
    z_wf, psi_wf = compute_wavefunction(E_j)
    psi_norm = psi_wf / np.max(np.abs(psi_wf))
    axes[1].plot(z_wf * 1e9, psi_norm * 45 + E_m, lw=1.5,
                 label=f"$n={2*idx+1}$: {E_m:.2f} meV")
    axes[1].axhline(E_m, color="gray", lw=0.6, ls=":")

axes[1].set_xlim(0, 6.5)
axes[1].set_ylim(0, E_soln_meV[4] + 130)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\psi(z)$")
axes[1].set_title("Odd-Parity Wavefunctions in Truncated Well")
axes[1].legend(loc="upper left", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Effect of the 6 nm box cutoff vs. exact harmonic oscillator levels
omega = np.sqrt(2 * e_0 / (m * z_pot_scale**2))
n_odd = 2 * np.arange(len(E_soln_meV)) + 1
E_exact_meV = (hbar * omega * (n_odd + 0.5)) / (1e-3 * e_0)

axes[2].plot(n_odd, E_exact_meV, "o--", color="#2ca02c", label="Infinite Harmonic Oscillator")
axes[2].plot(n_odd, E_soln_meV, "s-", color="#d62728", label="Truncated at $z = 6$ nm")
axes[2].axhline(360, color="gray", lw=1, ls=":", label="$V(6\\text{ nm}) = 360$ meV")
axes[2].set_xlabel("Quantum Number $n$ (odd)")
axes[2].set_ylabel("Eigenenergy $E_n$ (meV)")
axes[2].set_title("Box-Wall Confinement Shift")
axes[2].legend(loc="upper left", fontsize=8.5)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("parabolic_potential_well.png", dpi=150)
plt.show()