"""Particle Swarm Optimization for DYNAMIC router node placement in a
Wireless Mesh Network (WMN).

Network   : N_R mesh routers must be placed in an AREA x AREA field to serve
            N_C mobile mesh clients grouped in drifting hotspots.
Objective : maximise  0.7 * connectivity + 0.3 * coverage
              connectivity = size of largest connected router group / N_R
              coverage     = fraction of clients within radius R_COV of a router
            (connectivity gets more weight: a disconnected mesh is useless)
Links     : two routers are linked if distance <= R_LINK.
Particle  : whole placement = N_R (x, y) points  ->  vector of 2*N_R reals.
Dynamic   : clients move every epoch. The swarm is NOT restarted: personal and
            global bests are re-evaluated on the new client positions and PSO
            keeps running, so the routers track the moving demand.
"""
import numpy as np

rng = np.random.default_rng(5)

# ------------------------------------------------------------------ scenario
AREA, N_R, N_C = 64.0, 12, 60
R_COV, R_LINK = 8.0, 13.0
W_CONN, W_COV = 0.7, 0.3
EPOCHS, ITERS = 8, 25                  # 8 client-movement steps, 25 PSO iters each
SWARM = 30


class Clients:
    """3 hotspots that drift and bounce; clients scatter around them."""
    def __init__(self):
        self.centres = rng.uniform(12, AREA - 12, (3, 2))
        self.vel = rng.normal(0, 1, (3, 2)); self.vel *= 5 / np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.owner = rng.integers(0, 3, N_C)
        self.offset = rng.normal(0, 5, (N_C, 2))

    def step(self):
        self.centres += self.vel
        for k in range(3):
            for d in range(2):
                if not 8 <= self.centres[k, d] <= AREA - 8:
                    self.vel[k, d] *= -1
                    self.centres[k, d] = np.clip(self.centres[k, d], 8, AREA - 8)

    @property
    def pos(self):
        return np.clip(self.centres[self.owner] + self.offset, 0, AREA)


# ------------------------------------------------------------------ fitness
def metrics(flat, clients):
    r = flat.reshape(N_R, 2)
    d = np.linalg.norm(r[:, None] - r[None], axis=2)
    adj = (d <= R_LINK)
    seen, best = np.zeros(N_R, bool), 0                  # largest connected component
    for s in range(N_R):
        if seen[s]:
            continue
        stack, size = [s], 0
        seen[s] = True
        while stack:
            u = stack.pop(); size += 1
            for v in np.where(adj[u] & ~seen)[0]:
                seen[v] = True; stack.append(v)
        best = max(best, size)
    cov = (np.linalg.norm(clients[:, None] - r[None], axis=2).min(axis=1) <= R_COV).mean()
    return best / N_R, cov


def fitness(flat, clients):
    c, v = metrics(flat, clients)
    return W_CONN * c + W_COV * v


# ------------------------------------------------------------------ PSO
class Swarm:
    def __init__(self, clients):
        self.x = rng.uniform(0, AREA, (SWARM, 2 * N_R))
        self.v = rng.uniform(-3, 3, (SWARM, 2 * N_R))
        self.pbest = self.x.copy()
        self.reevaluate(clients)

    def reevaluate(self, clients):
        """Landscape changed (clients moved): old scores are stale -> recompute."""
        self.pbest_f = np.array([fitness(p, clients) for p in self.pbest])
        g = np.argmax(self.pbest_f)
        self.gbest, self.gbest_f = self.pbest[g].copy(), self.pbest_f[g]

    def run(self, clients, iters, w=0.72, c1=1.5, c2=1.5, vmax=6.0):
        for _ in range(iters):
            r1, r2 = rng.random(self.x.shape), rng.random(self.x.shape)
            self.v = (w * self.v + c1 * r1 * (self.pbest - self.x)
                      + c2 * r2 * (self.gbest - self.x))
            self.v = np.clip(self.v, -vmax, vmax)
            self.x = np.clip(self.x + self.v, 0, AREA)
            f = np.array([fitness(p, clients) for p in self.x])
            better = f > self.pbest_f
            self.pbest[better], self.pbest_f[better] = self.x[better], f[better]
            g = np.argmax(self.pbest_f)
            if self.pbest_f[g] > self.gbest_f:
                self.gbest, self.gbest_f = self.pbest[g].copy(), self.pbest_f[g]
        return self.gbest.copy()


# ------------------------------------------------------------------ simulation
if __name__ == "__main__":
    print(f"WMN: {N_R} routers | {N_C} mobile clients | field {AREA:.0f}x{AREA:.0f} | "
          f"coverage radius {R_COV} | link range {R_LINK}")
    print(f"PSO: swarm {SWARM}, {ITERS} iters/epoch, {EPOCHS} epochs (clients move each epoch)\n")

    clients = Clients()
    swarm = Swarm(clients.pos)

    # static baseline: optimise ONCE on the initial client layout, then never adapt
    static_swarm = Swarm(clients.pos)
    static_place = static_swarm.run(clients.pos, ITERS * 4)

    hdr = f"{'Epoch':<6}{'Dynamic PSO':^22}{'Static (no adapt)':^22}{'Random':^12}"
    sub = f"{'':<6}{'conn':>6}{'cov':>7}{'fit':>8}{'conn':>8}{'cov':>7}{'fit':>7}{'fit':>10}"
    print(hdr); print(sub); print("-" * 66)

    tot = np.zeros(3)
    for ep in range(EPOCHS):
        if ep > 0:
            clients.step()
        pos = clients.pos
        if ep > 0:
            swarm.reevaluate(pos)
        dyn = swarm.run(pos, ITERS)

        c1, v1 = metrics(dyn, pos);          f1 = W_CONN * c1 + W_COV * v1
        c2, v2 = metrics(static_place, pos); f2 = W_CONN * c2 + W_COV * v2
        f3 = np.mean([fitness(rng.uniform(0, AREA, 2 * N_R), pos) for _ in range(300)])
        tot += [f1, f2, f3]
        print(f"{ep:<6}{c1:>6.2f}{v1:>7.2f}{f1:>8.3f}{c2:>8.2f}{v2:>7.2f}{f2:>7.3f}{f3:>10.3f}")

    print("-" * 66)
    avg = tot / EPOCHS
    print(f"{'AVG':<6}{'':>13}{avg[0]:>8.3f}{'':>15}{avg[1]:>7.3f}{avg[2]:>10.3f}")
    print(f"\nDynamic PSO vs static placement: {100 * (avg[0] / avg[1] - 1):+.1f}% fitness")
    print(f"Dynamic PSO vs random placement: {100 * (avg[0] / avg[2] - 1):+.1f}% fitness")

    print("\nFinal router coordinates (last epoch):")
    for i, (x, y) in enumerate(dyn.reshape(N_R, 2), 1):
        print(f"  R{i:<2} ({x:5.1f}, {y:5.1f})")