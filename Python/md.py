import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters (matching C definitions)
alpha = 1.0     # Proportionality constant
N = 12          # Number of atoms
L = 10.0        # Initial domain size (Angstrom)
r0 = 2.0        # Equilibrium bond separation (Angstrom)
seed = 1        # Random number sequence seed
n_iters = 1000  # Number of relaxation steps (I = 0..999)


def Fij(rij):
    """Interatomic force F(r) derived from U(r) = -A/r^m + B/r^n (F = -dU/dr)."""
    A = 1.0
    n = 8
    m = 1
    B = m * A * (r0 ** (-m + n)) / n
    return -m * A * (rij ** (-m - 1)) + n * B * (rij ** (-n - 1))


def Uij(rij):
    """Pairwise interatomic potential energy U(r) = -A/r^m + B/r^n."""
    A = 1.0
    n = 8
    m = 1
    B = m * A * (r0 ** (-m + n)) / n
    return -A * (rij ** (-m)) + B * (rij ** (-n))


def total_potential_energy(x, y):
    """Compute total pairwise potential energy of the N-atom cluster."""
    dx = x[:, np.newaxis] - x[np.newaxis, :]
    dy = y[:, np.newaxis] - y[np.newaxis, :]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    upper_tri = np.triu_indices(N, k=1)
    return np.sum(Uij(dist[upper_tri]))


# 1. Evaluate and save the interatomic force curve Fij(r)
r_curve = np.arange(0.1, 4 * r0, 0.1)
F_curve = Fij(r_curve)
#np.savetxt("force_curve.csv", np.column_stack((r_curve, F_curve)), delimiter=",", header="rij_A,Fij", fmt=["%.6e", "%.6e"], comments="")

# 2. Initialize N atomic coordinates in [0, L]^2 with seed = 1
rng = np.random.default_rng(seed)
x = L * rng.random(N)
y = L * rng.random(N)

# Store full trajectories: shape (n_iters, N, 2) and potential energy history
traj = np.zeros((n_iters, N, 2))
energy_hist = np.zeros(n_iters)

traj[0, :, 0] = x
traj[0, :, 1] = y
energy_hist[0] = total_potential_energy(x, y)

F_ref = Fij(2 * r0)  # Negative scaling constant used in C code
max_step = L / 100.0

# 3. Steepest-descent relaxation loop (I = 1..999, atom i = 0 fixed)
for I in range(1, n_iters):
    for i in range(1, N):
        # Compute net pairwise force on atom i from all other atoms j != i
        dx_vec = x - x[i]
        dy_vec = y - y[i]
        rij = np.sqrt(dx_vec ** 2 + dy_vec ** 2)

        mask = np.arange(N) != i
        f_mag = Fij(rij[mask])
        Fxi = np.sum(f_mag * dx_vec[mask] / rij[mask])
        Fyi = np.sum(f_mag * dy_vec[mask] / rij[mask])

        # Note: Fij(2*r0) < 0, so dividing by F_ref flips sign to move downhill in energy
        dx = np.clip(alpha * Fxi / F_ref, -max_step, max_step)
        dy = np.clip(alpha * Fyi / F_ref, -max_step, max_step)

        x[i] += dx
        y[i] += dy

    traj[I, :, 0] = x
    traj[I, :, 1] = y
    energy_hist[I] = total_potential_energy(x, y)

# Save consolidated trajectories to CSV: (iteration, atom_id, x_A, y_A)
iter_col = np.repeat(np.arange(n_iters), N)
atom_col = np.tile(np.arange(N), n_iters)
x_col = traj[:, :, 0].ravel()
y_col = traj[:, :, 1].ravel()

#np.savetxt("trajectories.csv", np.column_stack((iter_col, atom_col, x_col, y_col)), delimiter=",", header="iteration,atom_id,x_A,y_A", fmt=["%d", "%d", "%.6e", "%.6e"], comments="")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Interatomic Force Law Fij(r) and Equilibrium Separation r0
axes[0].plot(r_curve, F_curve, color="#1f77b4", lw=2, label=r"$F_{ij}(r) = -m A r^{-m-1} + n B r^{-n-1}$")
axes[0].axhline(0, color="black", lw=0.8, ls="--")
axes[0].axvline(r0, color="#d62728", lw=1.2, ls=":", label=f"Equilibrium $r_0 = {r0:.1f}$ Å ($F=0$)")
axes[0].scatter([r0], [0.0], color="#d62728", zorder=5, s=45)
axes[0].set_xlim(1.2, 8.0)
axes[0].set_ylim(-0.35, 0.65)
axes[0].set_xlabel(r"Interatomic Separation $r_{ij}$ ($\mathrm{\AA}$)")
axes[0].set_ylabel("Pairwise Force $F_{ij}$ (arb. units)")
axes[0].set_title("Mie Interatomic Force Profile ($m=1, n=8$)")
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: Atomic relaxation paths and final equilibrium cluster (Iteration 999)
x_init, y_init = traj[0, :, 0], traj[0, :, 1]
x_final, y_final = traj[-1, :, 0], traj[-1, :, 1]

# Draw relaxation trajectories for each atom
for i in range(1, N):
    axes[1].plot(traj[:, i, 0], traj[:, i, 1], color="#7f7f7f", lw=0.9, alpha=0.55)

# Draw nearest-neighbor bonds (distance within 1.25 * r0) in the final cluster
for i in range(N):
    for j in range(i + 1, N):
        d_ij = np.hypot(x_final[j] - x_final[i], y_final[j] - y_final[i])
        if d_ij < 1.25 * r0:
            axes[1].plot([x_final[i], x_final[j]], [y_final[i], y_final[j]],
                         color="#2ca02c", lw=1.6, alpha=0.8, zorder=3)

axes[1].scatter(x_init[1:], y_init[1:], s=35, facecolors="none", edgecolors="#1f77b4",
                lw=1.2, label="Initial Positions ($I = 0$)")
axes[1].scatter(x_final[1:], y_final[1:], s=110, color="#2ca02c", edgecolor="black",
                zorder=4, label="Relaxed Cluster ($I = 999$)")
axes[1].scatter([x_final[0]], [y_final[0]], s=130, marker="s", color="#d62728", edgecolor="black",
                zorder=5, label="Fixed Anchor Atom ($i = 0$)")

axes[1].set_aspect("equal", adjustable="datalim")
axes[1].set_xlabel(r"$x$ ($\mathrm{\AA}$)")
axes[1].set_ylabel(r"$y$ ($\mathrm{\AA}$)")
axes[1].set_title("2D Cluster Self-Assembly & Bond Network")
axes[1].legend(loc="best", fontsize=8)
axes[1].grid(True, alpha=0.3)

# Panel 3: Total cluster potential energy convergence U(I)
axes[2].plot(np.arange(n_iters), energy_hist, color="#d62728", lw=2)
axes[2].set_xlim(0, n_iters - 1)
axes[2].set_xlabel("Relaxation Iteration $I$")
axes[2].set_ylabel("Total Potential Energy $U_{\\mathrm{total}}$ (arb. units)")
axes[2].set_title(f"Energy Minimization ($U_{{\\mathrm{{final}}}} = {energy_hist[-1]:.3f}$)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
#plt.savefig("molecular_dynamics.png", dpi=150)
plt.show()