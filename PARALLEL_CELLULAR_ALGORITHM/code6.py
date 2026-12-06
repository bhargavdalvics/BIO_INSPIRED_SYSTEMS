"""Parallel Cellular Algorithm (PCA) for BI-OBJECTIVE multi-reservoir operation.

System    : 3 reservoirs. R1 and R2 (parallel, upstream) release into R3
            (downstream), which also has its own local inflow and supplies demand.
            12 monthly time steps -> 36 decision variables (release of each
            reservoir in each month, as a fraction in [0, 1]).
Objectives (both minimised)
    f1 = water-supply deficit index  (mean squared relative shortage at R3, %^2)
    f2 = -annual hydropower energy   (GWh, negated so "less is better")
Constraints handled by repair in the simulator: storage in [Smin, Smax],
    release limited by available water, excess above Smax spills downstream,
    plus a penalty if end-of-year storage falls below 80 % of the initial one.

Cellular automaton
    * Population = 2-D torus of cells (10 x 10); each cell holds ONE solution.
    * Each cell has a fixed weight w that sets how it trades f1 vs f2
      (weights sweep along the grid, so neighbouring cells chase neighbouring
      parts of the Pareto front).
    * Transition rule (same rule for every cell, uses only the 8-cell Moore
      neighbourhood): pick the best neighbour under the cell's own Tchebycheff
      score, blend-crossover with it, mutate, and keep the child if it scores
      better for that cell.
    * Updates are SYNCHRONOUS and fully data-parallel: every cell is
      evaluated at once in one vectorised simulation (a "parallel" CA).
    * A global archive stores all non-dominated solutions found.
"""
import numpy as np

rng = np.random.default_rng(21)

# ------------------------------------------------------------------ reservoir system (Mm^3 / month)
T, NR = 12, 3
SMAX = np.array([800., 600., 1200.])
SMIN = np.array([100., 80., 200.])
S0 = np.array([500., 350., 700.])
RMAX = np.array([250., 200., 400.])
RMIN = np.array([10., 10., 20.])
H0 = np.array([30., 25., 40.])             # head (m) at empty storage
HB = np.array([50., 45., 60.])             # extra head (m) at full storage
K_E = 0.00245                              # GWh per (m head x Mm^3), eff. 0.9

months = np.arange(1, T + 1)
MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
wet = 0.35 + 1.9 * np.exp(-((months - 8) / 1.8) ** 2)            # monsoon peak in Aug
INFLOW = np.outer(wet, [150., 110., 90.])                       # (T, NR)
DEMAND = 220. + 120. * np.exp(-((months - 4) / 2.0) ** 2)       # dry-season peak in Apr


# ------------------------------------------------------------------ simulator (vectorised over cells)
def step_res(S, inflow, i, x):
    """one reservoir, one month, all cells at once."""
    avail = np.maximum(S + inflow - SMIN[i], 0)
    rel = np.minimum(RMIN[i] + x * (RMAX[i] - RMIN[i]), avail)
    S_new = S + inflow - rel
    spill = np.maximum(S_new - SMAX[i], 0)
    S_new = np.minimum(S_new, SMAX[i])
    return rel, spill, S_new


def simulate(X, detail=False):
    P = X.shape[0]
    X = X.reshape(P, T, NR)
    S = np.tile(S0, (P, 1))
    energy = np.zeros(P)
    dsum = np.zeros(P)
    rec = {"out3": [], "S": []}
    for t in range(T):
        rel1, sp1, S1 = step_res(S[:, 0], INFLOW[t, 0], 0, X[:, t, 0])
        rel2, sp2, S2 = step_res(S[:, 1], INFLOW[t, 1], 1, X[:, t, 1])
        in3 = INFLOW[t, 2] + rel1 + sp1 + rel2 + sp2
        rel3, sp3, S3 = step_res(S[:, 2], in3, 2, X[:, t, 2])
        S_new = np.stack([S1, S2, S3], 1)
        S_avg = (S + S_new) / 2
        for i, rel in enumerate((rel1, rel2, rel3)):             # turbines pass releases only
            head = H0[i] + HB[i] * S_avg[:, i] / SMAX[i]
            energy += K_E * head * np.minimum(rel, RMAX[i])
        out3 = rel3 + sp3                                        # water reaching the demand node
        dsum += (np.maximum(DEMAND[t] - out3, 0) / DEMAND[t]) ** 2
        S = S_new
        rec["out3"].append(out3); rec["S"].append(S_new)
    short = np.maximum(0.8 * S0.sum() - S.sum(1), 0) / S0.sum()  # terminal-storage penalty
    f1 = 100 * dsum / T + 200 * short
    f2 = -energy
    if detail:
        return f1, f2, np.array(rec["out3"]), np.array(rec["S"])
    return f1, f2


# ------------------------------------------------------------------ Pareto helpers
def nondominated(F):
    """boolean mask of non-dominated rows (minimisation)."""
    le = (F[:, None, :] <= F[None, :, :]).all(2)
    lt = (F[:, None, :] < F[None, :, :]).any(2)
    dom = (le & lt)                       # dom[i, j]: i dominates j
    return ~dom.any(0)


def hypervolume(F, ref):
    F = F[(F < ref).all(1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 0])]
    hv, prev = 0.0, ref[1]
    for f1, f2 in F:
        if f2 < prev:
            hv += (ref[0] - f1) * (prev - f2)
            prev = f2
    return hv


def update_archive(AX, AF, X, F, cap=120):
    X_all, F_all = np.vstack([AX, X]), np.vstack([AF, F])
    keep = nondominated(F_all)
    X_all, F_all = X_all[keep], F_all[keep]
    _, u = np.unique(np.round(F_all, 6), axis=0, return_index=True)
    X_all, F_all = X_all[u], F_all[u]
    if len(F_all) > cap:                                    # thin out by crowding distance
        o = np.argsort(F_all[:, 0]); X_all, F_all = X_all[o], F_all[o]
        gap = np.r_[np.inf, np.linalg.norm(np.diff(F_all, axis=0), axis=1)]
        gap[:-1] += gap[1:]; gap[-1] = np.inf
        idx = np.sort(np.argsort(-gap)[:cap])
        X_all, F_all = X_all[idx], F_all[idx]
    return X_all, F_all


# ------------------------------------------------------------------ cellular algorithm
ROWS, COLS, D = 10, 10, T * NR
N = ROWS * COLS
GENS = 200
P_MUT, SIGMA = 3 / D, 0.12

# weight per cell: snake scan so neighbouring cells get similar trade-off weights
order = np.arange(N).reshape(ROWS, COLS)
order[1::2] = order[1::2, ::-1]
W = (0.02 + 0.96 * order / (N - 1)).reshape(ROWS, COLS)

MOORE = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def tcheb(F, lo, hi, w):
    """Tchebycheff score of each cell for its own weight (lower = better)."""
    Fn = (F - lo) / (hi - lo)
    a, b = w * Fn[..., 0], (1 - w) * Fn[..., 1]
    return np.maximum(a, b) + 0.05 * (a + b)


def run_pca():
    X = rng.random((ROWS, COLS, D))
    F = np.stack(simulate(X.reshape(N, D)), 1).reshape(ROWS, COLS, 2)
    lo, hi = F.reshape(-1, 2).min(0), F.reshape(-1, 2).max(0)
    AX, AF = update_archive(np.empty((0, D)), np.empty((0, 2)), X.reshape(N, D), F.reshape(N, 2))
    ref = np.array([1.1, 1.1])                                          # in normalised space
    hv_log = []

    for g in range(GENS + 1):
        lo = np.minimum(lo, AF.min(0))
        hv = hypervolume((AF - lo) / (hi - lo), ref)
        hv_log.append(hv)
        if g % 25 == 0:
            print(f"gen {g:4d} | archive {len(AF):3d} | hypervolume {hv:6.3f} | "
                  f"best deficit {AF[:, 0].min():7.2f} | best energy {-AF[:, 1].min():7.1f} GWh")
        if g == GENS:
            break

        # --- neighbourhood: scores of all 8 neighbours for each cell (np.roll = torus)
        own = tcheb(F, lo, hi, W)
        n_scores = np.empty((8, ROWS, COLS)); n_genes = np.empty((8, ROWS, COLS, D))
        for k, (dr, dc) in enumerate(MOORE):
            Fk = np.roll(F, (-dr, -dc), axis=(0, 1))
            n_genes[k] = np.roll(X, (-dr, -dc), axis=(0, 1))
            n_scores[k] = tcheb(Fk, lo, hi, W)                          # neighbour judged by MY weight

        # --- transition rule: mate with best neighbour (70 %) or a random one (30 %)
        best_k = n_scores.argmin(0)
        rand_k = rng.integers(0, 8, (ROWS, COLS))
        pick = np.where(rng.random((ROWS, COLS)) < 0.7, best_k, rand_k)
        mate = np.take_along_axis(n_genes, pick[None, ..., None], axis=0)[0]

        r = rng.uniform(-0.2, 1.2, (ROWS, COLS, D))
        child = X + r * (mate - X)                                      # blend crossover
        mut = rng.random((ROWS, COLS, D)) < P_MUT
        child = np.clip(child + mut * rng.normal(0, SIGMA, child.shape), 0, 1)

        # --- evaluate ALL children at once (parallel step), synchronous replacement
        Fc = np.stack(simulate(child.reshape(N, D)), 1).reshape(ROWS, COLS, 2)
        AX, AF = update_archive(AX, AF, child.reshape(N, D), Fc.reshape(N, 2))
        better = tcheb(Fc, lo, hi, W) <= own
        X = np.where(better[..., None], child, X)
        F = np.where(better[..., None], Fc, F)

    return AX, AF, (lo, hi, ref), hv_log


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    print(f"Multi-reservoir system: 3 reservoirs (R1 || R2 -> R3), {T} months, {D} decision variables")
    print(f"Annual inflow {INFLOW.sum():.0f} Mm3 | annual demand {DEMAND.sum():.0f} Mm3 | "
          f"total capacity {SMAX.sum():.0f} Mm3")
    print(f"PCA: {ROWS}x{COLS} toroidal grid, Moore neighbourhood, {GENS} synchronous generations\n")

    AX, AF, (lo, hi, ref), hv_log = run_pca()

    # --- baselines
    budget = N * (GENS + 1)
    RX = rng.random((budget, D))
    RF = np.stack(simulate(RX), 1)
    rkeep = nondominated(RF)
    hv_rand = hypervolume((RF[rkeep] - lo) / (hi - lo), ref)
    hv_pca = hypervolume((AF - lo) / (hi - lo), ref)
    half = np.full((1, D), 0.5)
    f_half = np.stack(simulate(half), 1)[0]
    dominated_by = int((AF <= f_half).all(1).sum())

    o = np.argsort(AF[:, 0]); AX, AF = AX[o], AF[o]
    print(f"\nPareto front: {len(AF)} non-dominated solutions\n")
    print(f"{'#':>3}{'Deficit index (%^2)':>22}{'Energy (GWh)':>15}")
    for i in np.linspace(0, len(AF) - 1, min(10, len(AF))).astype(int):
        print(f"{i + 1:>3}{AF[i, 0]:>22.2f}{-AF[i, 1]:>15.1f}")

    print(f"\n{'Method':<34}{'Evaluations':>12}{'Hypervolume':>13}")
    print(f"{'Random search (non-dominated)':<34}{budget:>12}{hv_rand:>13.3f}")
    print(f"{'Parallel Cellular Algorithm':<34}{budget:>12}{hv_pca:>13.3f}")
    print(f"\nConstant 50% release policy: deficit {f_half[0]:.2f}, energy {-f_half[1]:.1f} GWh "
          f"-> dominated by {dominated_by} Pareto solutions")

    # --- compromise (knee) solution: closest to the ideal point in normalised space
    Fn = (AF - AF.min(0)) / (AF.max(0) - AF.min(0))
    k = np.argmin(np.linalg.norm(Fn, axis=1))
    f1, f2, out3, S = simulate(AX[k][None], detail=True)
    out3, S = out3[:, 0], S[:, 0]
    print(f"\nCompromise solution: deficit {f1[0]:.2f} | energy {-f2[0]:.1f} GWh")
    print(f"\n{'Month':<7}{'Demand':>8}{'Supplied':>10}{'Short':>8}{'S1':>7}{'S2':>7}{'S3':>8}")
    for t in range(T):
        print(f"{MONTH[t]:<7}{DEMAND[t]:>8.0f}{out3[t]:>10.0f}{max(DEMAND[t] - out3[t], 0):>8.0f}"
              f"{S[t, 0]:>7.0f}{S[t, 1]:>7.0f}{S[t, 2]:>8.0f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
        ax[0].scatter(RF[:, 0], -RF[:, 1], s=2, c="lightgrey", label="random search")
        ax[0].plot(AF[:, 0], -AF[:, 1], "o-", ms=3, c="tab:blue", label="PCA Pareto front")
        ax[0].scatter(*f_half * [1, -1], c="red", marker="x", label="constant 50% policy")
        ax[0].set_xlabel("Deficit index"); ax[0].set_ylabel("Energy (GWh)"); ax[0].legend()
        ax[0].set_title("Bi-objective trade-off")
        ax[1].plot(hv_log); ax[1].set_title("Hypervolume vs generation")
        ax[1].set_xlabel("generation")
        plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/pca_reservoir.png", dpi=110)
        print("\nSaved pca_reservoir.png")
    except ImportError:
        pass