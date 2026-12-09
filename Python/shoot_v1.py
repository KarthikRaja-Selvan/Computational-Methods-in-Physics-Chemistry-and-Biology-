import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19

# Grid and energy parameters
dE = 1e-3 * e_0
dz = 1e-10
z_max = 100e-10

# Replicate C loop bounds: E in [0, e_0), z in [dz, 100e-10)
E_vals = np.arange(0, e_0, dE)
z_vals = np.arange(dz, z_max, dz)
E_meV = E_vals / (1e-3 * e_0)

# Vectorized shooting method across all energies simultaneously
psi0 = np.zeros_like(E_vals)
psi1 = np.ones_like(E_vals)
prefactor = 2 * m * (dz / hbar) ** 2

for z in z_vals:
    V_z = e_0 * (z / z_max) ** 2
    psi2 = (prefactor * (V_z - E_vals) + 2) * psi1 - psi0
    psi0, psi1 = psi1, psi2

psi_final = psi2

# Save results to CSV
#results = np.column_stack((E_meV, psi_final))
#np.savetxt("schrodinger_results.csv", results, delimiter=",", header="E_meV,psi_infty", comments="")

# Detect sign changes in psi(z_max) to locate eigenvalues via linear interpolation
sign_changes = np.where(np.diff(np.sign(psi_final)) != 0)[0]
eigen_E_meV = []
for idx in sign_changes:
    e1, e2 = E_meV[idx], E_meV[idx + 1]
    p1, p2 = psi_final[idx], psi_final[idx + 1]
    e_zero = e1 - p1 * (e2 - e1) / (p2 - p1)
    eigen_E_meV.append(e_zero)

# --- Visualization ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1, 1.3]})

# Top Panel: Shooting curve psi(z_max) vs Energy
ax1.plot(E_meV, psi_final, color="#1f77b4", lw=1.5, label=r"$\psi(z_{\max})$")
ax1.axhline(0, color="black", lw=0.8, ls="--")
ax1.scatter(eigen_E_meV, np.zeros_like(eigen_E_meV), color="#d62728", zorder=5,
            label=f"Eigenvalues ({len(eigen_E_meV)} bound states)")

ax1.set_yscale("symlog", linthresh=1e2)
ax1.set_xlabel("Energy $E$ (meV)")
ax1.set_ylabel(r"$\psi(z_{\max})$ (symlog scale)")
ax1.set_title("1D Schrödinger Shooting Method: Boundary Value vs. Energy")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Bottom Panel: Parabolic Potential Well & First 4 Eigenfunctions
z_full = np.concatenate(([0.0], z_vals))
V_meV = (e_0 * (z_full / z_max) ** 2) / (1e-3 * e_0)
ax2.plot(z_full * 1e9, V_meV, color="black", lw=2, label="Potential $V(z)$")

for E_n in eigen_E_meV[:4]:
    E_joules = E_n * 1e-3 * e_0
    p0, p1 = 0.0, 1.0
    wf = [p0]
    for z in z_vals:
        V_z = e_0 * (z / z_max) ** 2
        p2 = (prefactor * (V_z - E_joules) + 2) * p1 - p0
        wf.append(p1)
        p0, p1 = p1, p2
    wf = np.array(wf)
    # Normalize amplitude for clean plotting at energy level E_n
    wf_scaled = (wf / np.max(np.abs(wf))) * 35 + E_n
    ax2.plot(z_full * 1e9, wf_scaled, lw=1.5, label=f"$E = {E_n:.1f}$ meV")
    ax2.axhline(E_n, color="gray", lw=0.5, ls=":")

ax2.set_xlim(0, 10)
ax2.set_ylim(0, max(eigen_E_meV[:4]) + 100)
ax2.set_xlabel("Position $z$ (nm)")
ax2.set_ylabel("Energy (meV) / Scaled $\psi(z)$")
ax2.set_title("Odd-Parity Harmonic Oscillator Eigenstates ($\psi(0) = 0$)")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("Odd-parity_Eigenstate.png", dpi=150)
plt.show()