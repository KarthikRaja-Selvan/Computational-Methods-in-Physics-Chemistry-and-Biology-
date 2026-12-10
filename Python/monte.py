import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters (matching C definitions)
dt = 1.0        # Time interval Delta t (ps)
N = 100         # Initial number of electrons in state i
T1 = 30.0       # Channel 1 scattering lifetime (ps)
T2 = 60.0       # Channel 2 scattering lifetime (ps)
seed = 1        # Random number sequence seed

P1 = dt / T1    # Probability of scattering into channel 1 per dt
P2 = dt / T2    # Probability of scattering into channel 2 per dt


def run_scattering_mc(rng, replicate_c_loop=True):
    """Run one Monte Carlo trajectory of two-channel electron decay."""
    t = 0.0
    ni, nf, ng = N, 0, 0
    history = [(t, ni, nf, ng)]

    while ni > 0:
        t += dt
        if replicate_c_loop:
            # Replicates the exact sequential loop behavior in the C code
            i = 0
            while i < ni:
                r = rng.random()
                if r < P1:
                    ni -= 1
                    nf += 1
                elif P1 < r < (P1 + P2):
                    ni -= 1
                    ng += 1
                i += 1
        else:
            # Simultaneous sampling of all ni electrons present at start of step dt
            r = rng.random(ni)
            n_to_f = np.sum(r < P1)
            n_to_g = np.sum((r >= P1) & (r < (P1 + P2)))
            ni -= (n_to_f + n_to_g)
            nf += n_to_f
            ng += n_to_g

        history.append((t, ni, nf, ng))

    return np.array(history)


# 1. Run primary trajectory with seed = 1 and export to CSV
rng_main = np.random.default_rng(seed)
traj = run_scattering_mc(rng_main, replicate_c_loop=True)

#np.savetxt("scattering_populations.csv", traj, delimiter=",", header="t_ps,ni,nf,ng", fmt=["%.1f", "%d", "%d", "%d"], comments="")

# 2. Run 500-trial Monte Carlo ensemble to compare against analytical rate equations
n_trials = 500
max_steps = 150
t_grid = np.arange(max_steps + 1) * dt
ensemble_ni = np.zeros((n_trials, max_steps + 1))
ensemble_nf = np.zeros((n_trials, max_steps + 1))
ensemble_ng = np.zeros((n_trials, max_steps + 1))

rng_ens = np.random.default_rng(seed)
for trial in range(n_trials):
    sim = run_scattering_mc(rng_ens, replicate_c_loop=False)
    steps_run = min(len(sim) - 1, max_steps)
    ensemble_ni[trial, :steps_run + 1] = sim[:steps_run + 1, 1]
    ensemble_nf[trial, :steps_run + 1] = sim[:steps_run + 1, 2]
    ensemble_ng[trial, :steps_run + 1] = sim[:steps_run + 1, 3]
    if steps_run < max_steps:
        # Hold final absorbed populations after ni reaches 0
        ensemble_nf[trial, steps_run + 1:] = sim[steps_run, 2]
        ensemble_ng[trial, steps_run + 1:] = sim[steps_run, 3]

# Exact analytical coupled rate-equation solutions:
# dN_i/dt = -(1/T1 + 1/T2) N_i  =>  tau_eff = (T1 * T2) / (T1 + T2) = 20 ps
tau_eff = 1.0 / (1.0 / T1 + 1.0 / T2)
Ni_exact = N * np.exp(-t_grid / tau_eff)
Nf_exact = N * (tau_eff / T1) * (1.0 - np.exp(-t_grid / tau_eff))
Ng_exact = N * (tau_eff / T2) * (1.0 - np.exp(-t_grid / tau_eff))

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: Single stochastic trajectory (seed = 1) vs. analytical curves
axes[0].step(traj[:, 0], traj[:, 1], where="post", color="#1f77b4", lw=1.8, label=r"Initial $n_i(t)$ (MC)")
axes[0].step(traj[:, 0], traj[:, 2], where="post", color="#2ca02c", lw=1.8, label=r"Channel 1 $n_f(t)$ (MC)")
axes[0].step(traj[:, 0], traj[:, 3], where="post", color="#ff7f0e", lw=1.8, label=r"Channel 2 $n_g(t)$ (MC)")
axes[0].plot(t_grid, Ni_exact, "--", color="#1f77b4", alpha=0.6, lw=1.2, label="Analytical Rate Eq.")
axes[0].plot(t_grid, Nf_exact, "--", color="#2ca02c", alpha=0.6, lw=1.2)
axes[0].plot(t_grid, Ng_exact, "--", color="#ff7f0e", alpha=0.6, lw=1.2)
axes[0].set_xlim(0, max(traj[-1, 0], 100))
axes[0].set_ylim(0, N + 5)
axes[0].set_xlabel("Time $t$ (ps)")
axes[0].set_ylabel("Electron Population")
axes[0].set_title(f"Single Monte Carlo Run ($N = {N}$, seed $= {seed}$)")
axes[0].legend(loc="center right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Panel 2: 500-Run Ensemble Mean ± 1 SD vs. Exact Exponential Decay
for ens_data, exact_curve, color, label in [
    (ensemble_ni, Ni_exact, "#1f77b4", r"$\langle n_i(t) \rangle$ ($\tau_{\mathrm{eff}} = 20$ ps)"),
    (ensemble_nf, Nf_exact, "#2ca02c", r"$\langle n_f(t) \rangle$ ($\tau_1 = 30$ ps)"),
    (ensemble_ng, Ng_exact, "#ff7f0e", r"$\langle n_g(t) \rangle$ ($\tau_2 = 60$ ps)")
]:
    mean_pop = ens_data.mean(axis=0)
    std_pop = ens_data.std(axis=0)
    axes[1].plot(t_grid, mean_pop, color=color, lw=2, label=label)
    axes[1].fill_between(t_grid, mean_pop - std_pop, mean_pop + std_pop, color=color, alpha=0.18)
    axes[1].plot(t_grid, exact_curve, "k:", lw=1.2)

axes[1].set_xlim(0, 120)
axes[1].set_ylim(0, N + 5)
axes[1].set_xlabel("Time $t$ (ps)")
axes[1].set_ylabel("Mean Population $\pm 1\sigma$")
axes[1].set_title(f"Ensemble Convergence ({n_trials} Trials vs. Exact)")
axes[1].legend(loc="center right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

# Panel 3: Final Branching Ratio Distribution (n_f vs. n_g at t -> infinity)
final_nf = ensemble_nf[:, -1]
final_ng = ensemble_ng[:, -1]
bins = np.arange(0, N + 2, 2) - 0.5
axes[2].hist(final_nf, bins=bins, color="#2ca02c", alpha=0.7, edgecolor="black",
             label=f"Channel 1 ($n_f$): mean $= {final_nf.mean():.1f}$ (exact $66.7$)")
axes[2].hist(final_ng, bins=bins, color="#ff7f0e", alpha=0.7, edgecolor="black",
             label=f"Channel 2 ($n_g$): mean $= {final_ng.mean():.1f}$ (exact $33.3$)")
axes[2].axvline(N * (tau_eff / T1), color="#2ca02c", ls="--", lw=1.5)
axes[2].axvline(N * (tau_eff / T2), color="#ff7f0e", ls="--", lw=1.5)
axes[2].set_xlim(10, 90)
axes[2].set_xlabel("Final Scattered Electron Count")
axes[2].set_ylabel("Frequency (out of 500 Trials)")
axes[2].set_title("Asymptotic Branching Ratio (2 : 1 Split)")
axes[2].legend(loc="upper right", fontsize=8.5)
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
#plt.savefig("monte_carlo.png", dpi=150)
plt.show()