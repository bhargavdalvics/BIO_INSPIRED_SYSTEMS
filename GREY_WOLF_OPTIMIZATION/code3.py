"""Grey Wolf Optimizer for WAREHOUSE order-picking route.

Warehouse : grid with shelf blocks, vertical pick aisles and cross-aisles.
            Pickers cannot cut through shelves, so distance = shortest WALKING
            path through aisles (BFS), not straight-line distance.
Task      : start at depot (entrance), visit every item on the pick list once,
            return to depot, minimise walking distance.
GWO       : random-key encoding (argsort of a real vector = pick order).
            Wolves move toward the mean of the alpha, beta, delta leaders.
"""
from collections import deque

import numpy as np

rng = np.random.default_rng(11)

# ------------------------------------------------------------------ warehouse layout
H, W = 19, 31
grid = np.ones((H, W), dtype=int)               # 1 = shelf (blocked), 0 = walkable
grid[0, :] = grid[H - 1, :] = grid[H // 2, :] = 0   # 3 cross-aisles
grid[:, ::3] = 0                                # vertical pick aisles every 3rd col
DEPOT = (H - 1, 0)                              # entrance, bottom-left

aisle_cells = [(r, c) for r in range(1, H - 1) for c in range(0, W, 3) if r != H // 2]
N_PICKS = 20
picks = [aisle_cells[i] for i in rng.choice(len(aisle_cells), N_PICKS, replace=False)]
nodes = [DEPOT] + picks                         # index 0 = depot


def bfs(src):
    dist = -np.ones((H, W), dtype=int)
    par = {}
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0 and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                par[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return dist, par


bfs_all = [bfs(n) for n in nodes]
D = np.array([[bfs_all[i][0][nodes[j]] for j in range(len(nodes))] for i in range(len(nodes))])


def walk_path(a, b):
    """actual cells walked from node a to node b."""
    _, par = bfs_all[a]
    cur, out = nodes[b], []
    while cur != nodes[a]:
        out.append(cur)
        cur = par[cur]
    return out[::-1]


# ------------------------------------------------------------------ route evaluation
def decode(keys):
    return np.argsort(keys) + 1


def route_len(order):
    p = np.concatenate([[0], order, [0]])
    return D[p[:-1], p[1:]].sum()


# ------------------------------------------------------------------ GWO
def gwo(pack=40, iters=500):
    X = rng.random((pack, N_PICKS))
    fit = np.array([route_len(decode(x)) for x in X])
    hist = []
    for it in range(iters + 1):
        idx = np.argsort(fit)
        leaders = [X[idx[k]].copy() for k in range(3)]       # alpha, beta, delta
        hist.append(fit[idx[0]])
        if it % 100 == 0:
            print(f"iter {it:4d} | alpha {fit[idx[0]]:5.0f} | beta {fit[idx[1]]:5.0f} "
                  f"| delta {fit[idx[2]]:5.0f} steps")
        if it == iters:
            break
        a = 2 * (1 - it / iters)                             # 2 -> 0
        for i in range(pack):
            new = np.zeros(N_PICKS)
            for L in leaders:
                A = 2 * a * rng.random(N_PICKS) - a
                C = 2 * rng.random(N_PICKS)
                new += L - A * np.abs(C * L - X[i])
            X[i] = np.clip(new / 3, 0, 1)
            fit[i] = route_len(decode(X[i]))
        w = np.argmax(fit)                                   # elitism
        X[w], fit[w] = leaders[0], route_len(decode(leaders[0]))
    return decode(X[np.argmin(fit)]), hist


# ------------------------------------------------------------------ baselines
def nearest_neighbour():
    left, cur, order = set(range(1, N_PICKS + 1)), 0, []
    while left:
        nxt = min(left, key=lambda j: D[cur, j])
        order.append(nxt); left.remove(nxt); cur = nxt
    return np.array(order)


def s_shape():
    """classic warehouse heuristic: sweep aisle by aisle, alternating direction."""
    by_aisle = {}
    for i, (r, c) in enumerate(picks, 1):
        by_aisle.setdefault(c, []).append((r, i))
    order = []
    for k, c in enumerate(sorted(by_aisle)):
        items = sorted(by_aisle[c], reverse=(k % 2 == 0))   # up, down, up...
        order += [i for _, i in items]
    return np.array(order)


if __name__ == "__main__":
    print(f"Warehouse {H}x{W} cells, {N_PICKS} pick locations, depot at bottom-left\n")
    best, hist = gwo()

    rand = np.mean([route_len(rng.permutation(N_PICKS) + 1) for _ in range(2000)])
    nn, ss, g = route_len(nearest_neighbour()), route_len(s_shape()), route_len(best)

    print("\nPick sequence : Depot -> " + " -> ".join(f"P{i}" for i in best) + " -> Depot")
    print(f"\n{'Method':<26}{'Steps':>7}")
    print(f"{'Random pick order (avg)':<26}{rand:>7.0f}")
    print(f"{'Nearest neighbour':<26}{nn:>7.0f}")
    print(f"{'S-shape (aisle sweep)':<26}{ss:>7.0f}")
    print(f"{'GWO':<26}{g:>7.0f}")
    print(f"\nGWO vs random: -{100 * (1 - g / rand):.1f}% | vs nearest neighbour: "
          f"{100 * (g / nn - 1):+.1f}% | vs S-shape: {100 * (g / ss - 1):+.1f}%")
    print(f"Walking time at 1.2 m/cell, 1.3 m/s: GWO {g * 1.2 / 1.3:.0f} s "
          f"vs random {rand * 1.2 / 1.3:.0f} s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
        ax[0].imshow(grid, cmap="Greys", vmin=0, vmax=2.2)
        seq = [0] + list(best) + [0]
        cells = [DEPOT]
        for a, b in zip(seq[:-1], seq[1:]):
            cells += walk_path(a, b)
        ys, xs = zip(*cells)
        ax[0].plot(np.array(xs) + 0.12, np.array(ys) + 0.12, c="tab:blue", lw=1.8, alpha=.8)
        for i, (r, c) in enumerate(picks, 1):
            ax[0].scatter(c, r, c="orange", s=70, zorder=3)
            ax[0].annotate(str(i), (c, r), fontsize=7, ha="center", va="center", zorder=4)
        ax[0].scatter(DEPOT[1], DEPOT[0], c="red", marker="*", s=220, zorder=5, label="Depot")
        ax[0].set_title(f"GWO pick route: {g:.0f} steps (grey = shelves)")
        ax[0].legend(loc="upper right"); ax[0].axis("off")
        ax[1].plot(hist); ax[1].set_title("Best distance vs iteration")
        ax[1].set_xlabel("iteration"); ax[1].set_ylabel("steps")
        plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/gwo_warehouse.png", dpi=110)
        print("Saved gwo_warehouse.png")
    except ImportError:
        pass