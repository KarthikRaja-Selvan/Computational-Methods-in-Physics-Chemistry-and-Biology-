import numpy as np
import matplotlib.pyplot as plt

# Physical constants (matching C definitions)
hbar = 1.05459e-34
m = 9.109534e-31
e_0 = 1.602189e-19
pi = 3.141593

# System and basis parameters
L = 300e-10   # Total box length (30 nm = 300 Å)
Nb = 6        # Number of sine basis functions
Nz = 80       # Number of integration strips


def V(z):
    """Finite square-well potential V(z) centered inside [0, L]."""
    lw = 100e-10          # Quantum well width (10 nm)
    V0 = 100 * 1e-3 * e_0 # Barrier height (100 meV)
    lb = (L - lw) / 2.0   # Barrier width on each side (10 nm)
    return np.where((z < lb) | (z > (lb + lw)), V0, 0.0)


def psi(z, k):
    """k-th infinite-box basis state (0-indexed: k=0 -> n=1)."""
    return np.sqrt(2.0 / L) * np.sin((k + 1) * pi * z / L)


def build_hamiltonian():
    """Assemble the Nb x Nb Hamiltonian matrix H_ij in meV."""
    dz = L / Nz
    z_grid = np.arange(Nz) * dz
    V_grid = V(z_grid)

    H = np.zeros((Nb, Nb))
    for i in range(Nb):
        for j in range(Nb):
            mij = 0.0
            # Diagonal kinetic energy term
            if i == j:
                mij += (hbar ** 2) * ((j + 1) ** 2) * (pi ** 2) / (2.0 * m * L ** 2)
            # Potential matrix element <psi_i | V(z) | psi_j>
            mij += np.sum(psi(z_grid, i) * V_grid * psi(z_grid, j) * dz)
            H[i, j] = mij / (1e-3 * e_0)  # Convert J -> meV
    return H


# 1. Construct and display the Hamiltonian matrix H_ij (in meV)
H_meV = build_hamiltonian()
#print("Hamiltonian Matrix H_ij (meV):")
#print(np.array2string(H_meV, precision=3, suppress_small=True))

# 2. Sweep energy E in [1, 99] meV and compute secular determinant det(H - E*I)
dE = 1.0
Emax = 100.0
E_vals = np.arange(dE, Emax, dE)
det_vals = np.array([np.linalg.det(H_meV - E * np.eye(Nb)) for E in E_vals])

# Detect zero-crossings in det(H - E*I) via linear interpolation
sign_idx = np.where(det_vals[:-1] * det_vals[1:] < 0)[0]
E_roots_meV = []
for idx in sign_idx:
    e1, e2 = E_vals[idx], E_vals[idx + 1]
    d1, d2 = det_vals[idx], det_vals[idx + 1]
    e_zero = e1 - d1 * (e2 - e1) / (d2 - d1)
    E_roots_meV.append(e_zero)

# Direct matrix diagonalization (exact eigenvalues & eigenvectors of H_meV)
eigvals_meV, eigvecs = np.linalg.eigh(H_meV)

#print("\nSecular Determinant Zero-Crossings (meV):", np.round(E_roots_meV, 3))
#print("Direct Diagonalization Eigenvalues (meV):", np.round(eigvals_meV, 3))

# 3. Save Hamiltonian matrix and secular determinant sweep to CSV files
#np.savetxt("hamiltonian_matrix.csv", H_meV, delimiter=",", fmt="%.6f")
#np.savetxt("secular_determinant.csv", np.column_stack((E_vals, det_vals)), delimiter=",", header="E_meV,det_M", fmt=["%.2f", "%.6e"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Secular determinant det(H - E*I) vs Energy
axes[0].plot(E_vals, det_vals, color="#1f77b4", lw=1.8, label=r"$\det(H - E I)$")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].scatter(E_roots_meV, np.zeros_like(E_roots_meV), color="#d62728", zorder=5, s=55,
                label=f"Roots ({len(E_roots_meV)} states < 100 meV)")
axes[0].set_yscale("symlog", linthresh=1e3)
axes[0].set_xlabel("Energy $E$ (meV)")
axes[0].set_ylabel(r"$\det(H - E I)$ (symlog scale)")
axes[0].set_title("Secular Determinant Sweep ($N_b = 6$)")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.3)

# Panel 2: Finite Quantum Well & Reconstructed Eigenstates psi_n(z) = sum_k c_{nk} phi_k(z)
z_fine = np.linspace(0, L, 500)
V_fine_meV = V(z_fine) / (1e-3 * e_0)
axes[1].plot(z_fine * 1e9, V_fine_meV, color="black", lw=2, label="Potential $V(z)$")

bound_mask = eigvals_meV < 100.0
for state_idx in np.where(bound_mask)[0]:
    E_n = eigvals_meV[state_idx]
    coeffs = eigvecs[:, state_idx]
    # Expand eigenstate in the sine basis set
    wf = sum(coeffs[k] * psi(z_fine, k) for k in range(Nb))
    # Fix sign convention so first lobe is positive
    if wf[np.argmax(np.abs(wf))] < 0:
        wf = -wf
    wf_scaled = (wf / np.max(np.abs(wf))) * 14 + E_n
    axes[1].plot(z_fine * 1e9, wf_scaled, lw=1.8,
                 label=f"$n={state_idx+1}$: $E = {E_n:.2f}$ meV")
    axes[1].axhline(E_n, color="gray", lw=0.6, ls=":")

axes[1].set_xlim(0, 30)
axes[1].set_ylim(-5, 115)
axes[1].set_xlabel("Position $z$ (nm)")
axes[1].set_ylabel("Energy (meV) / Scaled $\psi_n(z)$")
axes[1].set_title("Finite-Well Eigenstates & Barrier Tunneling")
axes[1].legend(loc="lower right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Basis-Set Convergence (Nb = 2 to 30) vs. Exact Transcendental Finite-Well Solution
Nb_list = np.arange(2, 32, 2)
E1_conv, E2_conv = [], []
dz_conv = L / 400
z_conv = np.arange(400) * dz_conv
V_conv = V(z_conv)

for nb_test in Nb_list:
    k_idx = np.arange(1, nb_test + 1)
    # Vectorized basis matrix: shape (nb_test, 400)
    Phi = np.sqrt(2.0 / L) * np.sin(np.outer(k_idx, pi * z_conv / L))
    H_test = (Phi * V_conv) @ Phi.T * dz_conv
    H_test[np.arange(nb_test), np.arange(nb_test)] += (hbar ** 2) * (k_idx ** 2) * (pi ** 2) / (2.0 * m * L ** 2)
    evals = np.linalg.eigvalsh(H_test / (1e-3 * e_0))
    E1_conv.append(evals[0])
    E2_conv.append(evals[1])

axes[2].plot(Nb_list, E1_conv, "o-", color="#1f77b4", label="Ground State $E_1$")
axes[2].plot(Nb_list, E2_conv, "s-", color="#ff7f0e", label="1st Excited State $E_2$")
axes[2].set_xlabel("Number of Sine Basis Functions $N_b$")
axes[2].set_ylabel("Eigenenergy (meV)")
axes[2].set_title("Rayleigh-Ritz Basis Convergence")
axes[2].legend(loc="upper right")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("finite_quantum_wells.png", dpi=150)
plt.show()
