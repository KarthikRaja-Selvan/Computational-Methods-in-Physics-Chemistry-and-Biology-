import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
z_max = 100e-10


def psi_at_inf(E, return_wavefunction=False):
    """Integrate the 1D time-independent Schrödinger equation from z = 0 to z_max."""
    dz = 1e-10
    psi0, psi1 = 0.0, 1.0

    z_grid = [0.0, dz] if return_wavefunction else None
    psi_grid = [psi0, psi1] if return_wavefunction else None

    z = dz
    while z < z_max:
        V_z = e_0 * (z / z_max) ** 2
        psi2 = (2 * m * (dz / hbar) ** 2 * (V_z - E) + 2) * psi1 - psi0
        psi0, psi1 = psi1, psi2
        z += dz
        if return_wavefunction:
            z_grid.append(z)
            psi_grid.append(psi2)

    if return_wavefunction:
        return psi2, np.array(z_grid), np.array(psi_grid)
    return psi2


# Main energy sweep and root-bracketing loop
dE = 1e-3 * e_0
E_list = []
Y_list = []
eigenvalues_meV = []

Y1 = psi_at_inf(0.0)
E_list.append(0.0)
Y_list.append(Y1)

E = dE
while E < e_0:
    Y2 = psi_at_inf(E)
    E_list.append(E / (1e-3 * e_0))
    Y_list.append(Y2)

    if Y1 * Y2 < 0:
        # Exact linear interpolation formula from the C code
        E_eig_meV = (abs(Y1) * dE / (abs(Y1) + abs(Y2)) + E - dE) / (1e-3 * e_0)
        eigenvalues_meV.append(E_eig_meV)

    Y1 = Y2
    E += dE

# Save detected eigenvalues to CSV
#eigen_table = np.column_stack((np.arange(1, len(eigenvalues_meV) + 1), eigenvalues_meV))
#np.savetxt("eigenvalues.csv", eigen_table, delimiter=",", header="state_index,E_meV", fmt=["%d", "%.6f"], comments="")

# --- Visualization ---
E_arr = np.array(E_list)
Y_arr = np.array(Y_list)
eig_arr = np.array(eigenvalues_meV)

# Analytical odd-parity harmonic oscillator levels: E_n = hbar * omega * (n + 1/2), n = 1, 3, 5...
omega = np.sqrt(2 * e_0 / (m * z_max**2))
n_odd = 2 * np.arange(len(eig_arr)) + 1
E_exact_meV = (hbar * omega * (n_odd + 0.5)) / (1e-3 * e_0)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Shooting curve Y(E) with interpolated zero crossings
axes[0].plot(E_arr, Y_arr, color="#1f77b4", lw=1.4, label=r"$\psi(z_{\max}, E)$")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].scatter(eig_arr, np.zeros_like(eig_arr), color="#d62728", zorder=5,
                label=f"Interpolated Roots ({len(eig_arr)})")
axes[0].set_yscale("symlog", linthresh=1e2)
axes[0].set_xlabel("Energy $E$ (meV)")
axes[0].set_ylabel(r"$\psi(z_{\max}, E)$ (symlog)")
axes[0].set_title("Sign-Change Root Bracketing")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Panel 2: Parabolic potential well & first 5 bound-state wavefunctions
z_plot = np.linspace(0, z_max, 400)
V_plot_meV = (e_0 * (z_plot / z_max) ** 2) / (1e-3 * e_0)
axes[1].plot(z_plot * 1e9, V_plot_meV, color="black", lw=2, label="Potential $V(z)$")

for idx, E_n_meV in enumerate(eig_arr[:5]):
    _, z_wf, psi_wf = psi_at_inf(E_n_meV * 1e-3 * e_0, return_wavefunction=True)
    # Trim exponential tail beyond classical turning point for clean display
    mask = z_wf <= z_max
    psi_norm = psi_wf[mask] / np.max(np.abs(psi_wf[mask]))
    axes[1].plot(z_wf[mask] * 1e9, psi_norm * 40 + E_n_meV, lw=1.5,
                 label=f"$n={2*idx+1}$: {E_n_meV:.1f} meV")
    axes[1].axhline(E_n_meV, color="gray", lw=0.6, ls=":")

axes[1].set_xlim(0, 10)
axes[1].set_ylim(0, eig_arr[4] + 120)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\psi(z)$")
axes[1].set_title("Odd-Parity Eigenstates in Well")
axes[1].legend(loc="upper left", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Numerical vs. Analytical Eigenvalues & Finite-Well Truncation
axes[2].plot(n_odd, E_exact_meV, "o--", color="#2ca02c", label="Analytical Harmonic Oscillator")
axes[2].plot(n_odd, eig_arr, "s-", color="#d62728", label="Shooting + Linear Interpolation")
axes[2].axhline(1000, color="gray", lw=1, ls=":", label="Box Wall Cutoff ($V(z_{\max}) = 1000$ meV)")
axes[2].set_xlabel("Quantum Number $n$ (odd)")
axes[2].set_ylabel("Eigenenergy $E_n$ (meV)")
axes[2].set_title("Numerical vs. Analytical Spectrum")
axes[2].legend(loc="upper left", fontsize=8.5)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("Numerical_vs_Analytical_Eigenvalues.png", dpi=150)
plt.show()