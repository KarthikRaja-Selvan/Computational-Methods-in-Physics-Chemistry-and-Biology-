import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
epsilon_0 = 8.854188e-12
pi = 3.141593

# Grid parameters
dE = 1e-3 * e_0
dr = 0.001e-10
r_max = 10e-10  # 10 Å = 1.0 nm radial cutoff

# Replicate C grids: E in [-20*e_0, 0), r in [dr, 10e-10)
E_vals = np.arange(-20 * e_0, 0.0, dE)
r_vals = np.arange(dr, r_max, dr)
E_eV = E_vals / e_0
E_meV = E_vals / (1e-3 * e_0)


def V(r):
    """Coulomb potential V(r) = -e^2 / (4 * pi * epsilon_0 * r)."""
    return -e_0 * e_0 / (4 * pi * epsilon_0 * r)


# Vectorized radial shooting integration across all energies simultaneously
psi0 = np.ones_like(E_vals)
psi1 = np.ones_like(E_vals)
prefactor = 2 * m * (dr / hbar) ** 2

for r in r_vals:
    V_r = V(r)
    psi2 = (r * (prefactor * (V_r - E_vals) + 2) * psi1 + (-r + dr) * psi0) / (r + dr)
    psi0, psi1 = psi1, psi2

Y_final = psi2

# Detect sign changes (Y1 * Y2 < 0) and apply exact linear interpolation
sign_idx = np.where(Y_final[:-1] * Y_final[1:] < 0)[0]
Y1 = Y_final[sign_idx]
Y2 = Y_final[sign_idx + 1]
E_upper = E_vals[sign_idx + 1]

E_soln = np.abs(Y1) * dE / (np.abs(Y1) + np.abs(Y2)) + E_upper - dE
E_soln_meV = E_soln / (1e-3 * e_0)
E_soln_eV = E_soln / e_0


def compute_radial_wf(E_joules):
    """Integrate radial wavefunction R(r) from r = 0 to r_max for a single energy E."""
    p0, p1 = 1.0, 1.0
    r_list = [0.0]
    R_list = [p0]
    for r in r_vals:
        r_list.append(r)
        R_list.append(p1)
        p2 = (r * (prefactor * (V(r) - E_joules) + 2) * p1 + (-r + dr) * p0) / (r + dr)
        p0, p1 = p1, p2
    return np.array(r_list), np.array(R_list)


# Save eigenvalues and radial wavefunctions to CSV files
#eig_data = np.column_stack((np.arange(1, len(E_soln_meV) + 1), E_soln_meV))
#np.savetxt("eigenvalues.csv", eig_data, delimiter=",", header="state_index,E_meV", fmt=["%d", "%.6f"], comments="")

wf_rows = []
for n, (E_j, E_m) in enumerate(zip(E_soln, E_soln_meV), start=1):
    r_arr, R_arr = compute_radial_wf(E_j)
    #print(f"n = {n}: E = {E_m:.3f} meV ({E_m / 1000:.4f} eV)")
    n_col = np.full_like(r_arr, n)
    E_col = np.full_like(r_arr, E_m)
    wf_rows.append(np.column_stack((n_col, E_col, r_arr, R_arr)))

#np.savetxt("wavefunctions.csv", np.vstack(wf_rows), delimiter=",", header="state_index,E_meV,r_m,R", fmt=["%d", "%.6f", "%.6e", "%.6f"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Shooting curve R(r_max, E) vs Energy
axes[0].plot(E_eV, Y_final, color="#1f77b4", lw=1.2, label=r"$R(10\text{ \AA}, E)$")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].scatter(E_soln_eV, np.zeros_like(E_soln_eV), color="#d62728", zorder=5,
                label=f"Bound States ({len(E_soln_eV)} roots)")
axes[0].set_yscale("symlog", linthresh=1e1)
axes[0].set_xlabel("Energy $E$ (eV)")
axes[0].set_ylabel(r"$R(10\text{ \AA})$ (symlog scale)")
axes[0].set_title("Hydrogen $s$-State Shooting Curve")
axes[0].legend(loc="lower left")
axes[0].grid(True, alpha=0.3)

# Panel 2: Radial Probability Density P(r) = 4*pi*r^2*|R(r)|^2 (normalized)
for idx, (E_j, E_ev) in enumerate(zip(E_soln[:3], E_soln_eV[:3]), start=1):
    r_wf, R_wf = compute_radial_wf(E_j)
    # Normalize radial probability density so integral P(r) dr = 1
    P_r = (r_wf ** 2) * (R_wf ** 2)
    P_r /= np.trapezoid(P_r, r_wf * 1e10)
    axes[1].plot(r_wf * 1e10, P_r, lw=1.8, label=f"${idx}s$: $E = {E_ev:.2f}$ eV")

axes[1].set_xlim(0, 10)
axes[1].set_xlabel(r"Radius $r$ ($\mathrm{\AA}$)")
axes[1].set_ylabel(r"Normalized Radial Density $r^2 |R_{n0}(r)|^2$ ($\mathrm{\AA}^{-1}$)")
axes[1].set_title("Radial Probability Densities ($1s, 2s, 3s$)")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)

# Panel 3: Numerical vs. Bohr Formula E_n = -13.606 / n^2 eV
n_vals = np.arange(1, len(E_soln_eV) + 1)
a_0 = 4 * pi * epsilon_0 * hbar ** 2 / (m * e_0 ** 2)
E_bohr_eV = -(e_0 ** 2 / (8 * pi * epsilon_0 * a_0)) / (n_vals ** 2) / e_0

axes[2].plot(n_vals, E_bohr_eV, "o--", color="#2ca02c", label=r"Analytical Bohr ($-13.606 / n^2$ eV)")
axes[2].plot(n_vals, E_soln_eV, "s-", color="#d62728", label=r"Numerical ($r_{\max} = 10\text{ \AA}$)")
axes[2].set_xticks(n_vals)
axes[2].set_xlabel("Principal Quantum Number $n$")
axes[2].set_ylabel("Energy $E_n$ (eV)")
axes[2].set_title("Numerical Spectrum vs. Bohr Model")
axes[2].legend(loc="lower right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("hydrogen_solution.png", dpi=150)
plt.show()