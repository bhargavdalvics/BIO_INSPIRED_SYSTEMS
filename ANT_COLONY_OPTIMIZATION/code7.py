"""Ant Colony Optimization (MAX-MIN Ant System) for CLOUD TASK SCHEDULING.

Problem   : assign N independent tasks (length in million instructions, MI) to M
            heterogeneous VMs (speed in MIPS). Minimise MAKESPAN = time at which
            the last VM finishes.  ETC[t, v] = length[t] / mips[v].
Pheromone : tau[t, v] = desirability of putting task t on VM v.
Ant walk  : tasks are visited longest-first with random noise (so every ant explores a
            different but sensible order); for each task the ant picks a VM
            with probability  ~  tau^alpha * eta^beta  where
            eta = 1 / (current finish time of VM v + ETC[t, v])
            (dynamic heuristic: prefers fast VMs that are not already busy).
Update    : evaporate, then only the best ant deposits (Q / makespan);
            tau is clamped to [tau_min, tau_max] (MMAS) to avoid early stagnation.
"""
import numpy as np

rng = np.random.default_rng(3)

# ------------------------------------------------------------------ workload
N_TASKS, N_VMS = 60, 8
length = rng.integers(2_000, 40_000, N_TASKS).astype(float)             # MI
mips = np.array([500, 600, 800, 1000, 1200, 1500, 1800, 2200], float)   # VM speeds
ETC = length[:, None] / mips[None, :]                                   # seconds

LOWER_BOUND = length.sum() / mips.sum()          # perfect load balance (unreachable bound)


def evaluate(assign):
    """assign[t] = VM index. returns (makespan, per-VM busy time)."""
    busy = np.zeros(N_VMS)
    np.add.at(busy, assign, ETC[np.arange(N_TASKS), assign])
    return busy.max(), busy


def local_search(assign):
    """hill-climb: try moving/swapping tasks off the busiest VM while makespan improves."""
    assign = assign.copy()
    ms, busy = evaluate(assign)
    improved = True
    while improved:
        improved = False
        worst = busy.argmax()
        for t in np.where(assign == worst)[0]:
            for v in range(N_VMS):
                if v == worst:
                    continue
                if busy[v] + ETC[t, v] < ms - 1e-9:                  # simple move
                    assign[t] = v
                    ms, busy = evaluate(assign)
                    improved = True
                    break
                for u in np.where(assign == v)[0]:                   # swap t <-> u
                    nb_w = busy[worst] - ETC[t, worst] + ETC[u, worst]
                    nb_v = busy[v] - ETC[u, v] + ETC[t, v]
                    if max(nb_w, nb_v) < ms - 1e-9:
                        assign[t], assign[u] = v, worst
                        ms, busy = evaluate(assign)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return assign


# ------------------------------------------------------------------ ACO
def aco(ants=25, iters=120, alpha=1.0, beta=3.0, rho=0.12, Q=1.0):
    tau_max, tau_min = 1.0, 0.01
    tau = np.full((N_TASKS, N_VMS), tau_max)
    best_assign, best_ms = None, np.inf
    hist = []

    for it in range(iters + 1):
        it_best_assign, it_best_ms = None, np.inf
        for _ in range(ants):
            finish = np.zeros(N_VMS)
            assign = np.empty(N_TASKS, int)
            noisy = length * rng.uniform(0.6, 1.4, N_TASKS)          # longest-first + noise
            for t in np.argsort(-noisy):
                eta = 1.0 / (finish + ETC[t])                        # dynamic heuristic
                p = (tau[t] ** alpha) * (eta ** beta)
                v = rng.choice(N_VMS, p=p / p.sum())
                assign[t] = v
                finish[v] += ETC[t, v]
            ms = finish.max()
            if ms < it_best_ms * 1.02:                               # polish promising ants only
                assign = local_search(assign)
                ms = evaluate(assign)[0]
            if ms < it_best_ms:
                it_best_ms, it_best_assign = ms, assign
        if it_best_ms < best_ms:
            best_ms, best_assign = it_best_ms, it_best_assign.copy()
        hist.append(best_ms)

        if it % 20 == 0:
            print(f"iter {it:4d} | iteration best {it_best_ms:8.2f} s | global best {best_ms:8.2f} s")
        if it == iters:
            break

        tau *= (1 - rho)                                             # evaporation
        tau[np.arange(N_TASKS), best_assign] += Q / best_ms * (LOWER_BOUND)  # best-ant deposit
        tau = np.clip(tau, tau_min, tau_max)                         # MMAS bounds
    return best_assign, hist


# ------------------------------------------------------------------ baselines
def round_robin():
    return np.arange(N_TASKS) % N_VMS


def random_avg(n=2000):
    return np.mean([evaluate(rng.integers(0, N_VMS, N_TASKS))[0] for _ in range(n)])


def greedy_ect():
    """tasks in arrival order -> VM with earliest completion time."""
    finish, assign = np.zeros(N_VMS), np.empty(N_TASKS, int)
    for t in range(N_TASKS):
        v = np.argmin(finish + ETC[t]); assign[t] = v; finish[v] += ETC[t, v]
    return assign


def min_min():
    """classic heuristic: repeatedly schedule the task with the smallest best completion time."""
    finish, assign, left = np.zeros(N_VMS), np.empty(N_TASKS, int), set(range(N_TASKS))
    while left:
        t, v = min(((t, np.argmin(finish + ETC[t])) for t in left),
                   key=lambda tv: (finish + ETC[tv[0]])[tv[1]])
        assign[t] = v; finish[v] += ETC[t, v]; left.remove(t)
    return assign


def lpt():
    """longest task first -> earliest-completion VM."""
    finish, assign = np.zeros(N_VMS), np.empty(N_TASKS, int)
    for t in np.argsort(-length):
        v = np.argmin(finish + ETC[t]); assign[t] = v; finish[v] += ETC[t, v]
    return assign


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    print(f"Cloud: {N_TASKS} tasks ({length.min():.0f}-{length.max():.0f} MI) on {N_VMS} VMs "
          f"({mips.min():.0f}-{mips.max():.0f} MIPS)")
    print(f"Lower bound on makespan (perfect balance): {LOWER_BOUND:.2f} s\n")

    best, hist = aco()
    ms, busy = evaluate(best)

    results = [
        ("Random assignment (avg)", random_avg(), None),
        ("Round robin", *evaluate(round_robin())[:1], evaluate(round_robin())[1]),
        ("Greedy ECT (arrival order)", evaluate(greedy_ect())[0], evaluate(greedy_ect())[1]),
        ("Min-Min", evaluate(min_min())[0], evaluate(min_min())[1]),
        ("LPT + earliest completion", evaluate(lpt())[0], evaluate(lpt())[1]),
        ("ACO (MMAS)", ms, busy),
    ]

    print(f"\n{'Method':<30}{'Makespan (s)':>13}{'vs bound':>10}{'Utilisation':>13}")
    for name, m, b in results:
        util = f"{100 * b.sum() / (N_VMS * m):.1f}%" if b is not None else "-"
        print(f"{name:<30}{m:>13.2f}{100 * (m / LOWER_BOUND - 1):>9.1f}%{util:>13}")

    print(f"\nACO vs random : -{100 * (1 - ms / results[0][1]):.1f}%")
    print(f"ACO vs Min-Min: {100 * (ms / results[3][1] - 1):+.1f}%")

    print(f"\n{'VM':<5}{'MIPS':>6}{'#Tasks':>8}{'Busy (s)':>10}")
    for v in range(N_VMS):
        print(f"VM{v + 1:<3}{mips[v]:>6.0f}{(best == v).sum():>8}{busy[v]:>10.2f}")

    print("\nFirst 12 task assignments (task -> VM):")
    print("  " + ", ".join(f"T{t + 1}->VM{best[t] + 1}" for t in range(12)))