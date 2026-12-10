import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
epsilon_0 = 8.854188e-12
pi = 3.141593

# Radial and variational parameter grids matching C loop bounds
dr = 0.01e-10
r_vals = np.arange(dr, 10e-10, dr)
lambda_vals = np.arange(0.01e-10, 5e-10, 0.01e-10)

# Broadcast 2D grid (n_lambda x n_r) to compute N and D simultaneously
lam = lambda_vals[:, np.newaxis]
r = r_vals[np.newaxis, :]

weight = np.exp(-2 * r / lam) * (r ** 2)
kinetic_term = -(hbar ** 2 / (2 * m)) * (-2 / (lam * r) + 1 / (lam ** 2))
potential_term = -(e_0 ** 2) / (4 * pi * epsilon_0 * r)

N = np.sum((kinetic_term + potential_term) * weight, axis=1) * (4 * pi * dr)
D = np.sum(weight, axis=1) * (4 * pi * dr)
Etrial_eV = (N / D) / e_0
lambda_A = lambda_vals / 1e-10

# Locate numerical variational minimum
min_idx = np.argmin(Etrial_eV)
lam_min_A = lambda_A[min_idx]
E_min_eV = Etrial_eV[min_idx]

# Analytical Bohr radius and ground-state energy
a0_A = (4 * pi * epsilon_0 * hbar ** 2 / (m * e_0 ** 2)) / 1e-10
E0_exact_eV = -(e_0 ** 2 / (8 * pi * epsilon_0 * (a0_A * 1e-10))) / e_0

#print(f"Numerical Minimum:  lambda = {lam_min_A:.4f} Å, E_trial = {E_min_eV:.4f} eV")
#print(f"Analytical Exact:   a_0    = {a0_A:.4f} Å, E_0     = {E0_exact_eV:.4f} eV")

# Save results to CSV
#results = np.column_stack((lambda_A, Etrial_eV))
#np.savetxt("variational_results.csv", results, delimiter=",", header="lambda_Angstrom,Etrial_eV", fmt=["%.6f", "%.6f"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Full variational energy curve E_trial(lambda)
axes[0].plot(lambda_A, Etrial_eV, color="#1f77b4", lw=2, label=r"$E_{\mathrm{trial}}(\lambda) = \langle \psi | H | \psi \rangle / \langle \psi | \psi \rangle$")
axes[0].scatter([lam_min_A], [E_min_eV], color="#d62728", zorder=5, s=50,
                label=f"Min: ({lam_min_A:.2f} Å, {E_min_eV:.2f} eV)")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].set_ylim(-16, 25)
axes[0].set_xlabel(r"Variational Parameter $\lambda$ ($\mathrm{\AA}$)")
axes[0].set_ylabel(r"Trial Energy $E_{\mathrm{trial}}$ (eV)")
axes[0].set_title("Variational Principle Energy Curve")
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: Zoomed view around the Bohr radius minimum + kinetic/potential breakdown
T_eV = (np.sum(kinetic_term * weight, axis=1) * (4 * pi * dr) / D) / e_0
V_eV = (np.sum(potential_term * weight, axis=1) * (4 * pi * dr) / D) / e_0

axes[1].plot(lambda_A, Etrial_eV, color="#1f77b4", lw=2, label=r"Total $E_{\mathrm{trial}} = \langle T \rangle + \langle V \rangle$")
axes[1].plot(lambda_A, T_eV, "--", color="#ff7f0e", lw=1.5, label=r"Kinetic $\langle T \rangle \propto 1/\lambda^2$")
axes[1].plot(lambda_A, V_eV, "--", color="#2ca02c", lw=1.5, label=r"Potential $\langle V \rangle \propto -1/\lambda$")
axes[1].axvline(a0_A, color="#d62728", ls=":", lw=1.2, label=f"Bohr Radius $a_0 = {a0_A:.3f}$ Å")
axes[1].set_xlim(0.2, 2.5)
axes[1].set_ylim(-35, 35)
axes[1].set_xlabel(r"Variational Parameter $\lambda$ ($\mathrm{\AA}$)")
axes[1].set_ylabel("Energy Expectation Value (eV)")
axes[1].set_title("Kinetic vs. Potential Trade-Off")
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Trial radial probability density P(r) = 4*pi*r^2*|psi(r)|^2 for different lambda
r_plot_A = r_vals / 1e-10
for lam_test_A, style, label_prefix in [
    (0.25, "--", "Compressed"),
    (lam_min_A, "-", "Optimal (1s)"),
    (1.20, "-.", "Diffuse")
]:
    P_r = 4 * pi * (r_vals ** 2) * np.exp(-2 * r_vals / (lam_test_A * 1e-10))
    P_r /= np.trapezoid(P_r, r_plot_A)
    axes[2].plot(r_plot_A, P_r, style, lw=1.8, label=f"{label_prefix}: $\\lambda = {lam_test_A:.2f}$ Å")

axes[2].set_xlim(0, 5)
axes[2].set_xlabel(r"Radial Distance $r$ ($\mathrm{\AA}$)")
axes[2].set_ylabel(r"Normalized Radial Density $P(r)$ ($\mathrm{\AA}^{-1}$)")
axes[2].set_title(r"Trial Wavefunction Density $P(r) \propto r^2 e^{-2r/\lambda}$")
axes[2].legend(loc="upper right", fontsize=8.5)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("Hydrogen-Variational_calculation.png", dpi=150)
plt.show()