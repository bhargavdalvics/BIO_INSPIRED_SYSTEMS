"""Evolve an image using semi-transparent polygons with a genetic algorithm.

Individual  : list of N polygons, each = (RGBA colour, K vertices)
Fitness     : MSE between rendered individual and target (lower = better)
Selection   : tournament
Crossover   : per-polygon uniform crossover
Mutation    : jitter colour / move vertex / swap draw order
Elitism     : best individuals carried over unchanged
"""
import random
import numpy as np
from PIL import Image, ImageDraw

random.seed(0)
np.random.seed(0)

W = H = 64
N_POLY = 40          # polygons per individual
N_VERTS = 3          # triangles
POP = 30
GENS = 1500
ELITE = 2
P_MUT = 0.15
TOURN = 3


# ---------- target image (synthetic, so script is self-contained) ----------
def make_target():
    img = Image.new("RGB", (W, H), (20, 30, 90))
    d = ImageDraw.Draw(img)
    d.ellipse([12, 12, 52, 52], fill=(240, 200, 40))
    d.rectangle([0, 44, W, H], fill=(30, 120, 50))
    d.polygon([(32, 8), (22, 30), (42, 30)], fill=(200, 40, 40))
    return img


TARGET = make_target()
TARGET_ARR = np.asarray(TARGET, dtype=np.float32)


# ---------- representation ----------
def rand_poly():
    cx, cy = random.randint(0, W), random.randint(0, H)
    pts = [(int(np.clip(cx + random.randint(-20, 20), 0, W)),
            int(np.clip(cy + random.randint(-20, 20), 0, H))) for _ in range(N_VERTS)]
    col = (random.randint(0, 255), random.randint(0, 255),
           random.randint(0, 255), random.randint(30, 120))
    return [col, pts]


def rand_individual():
    return [rand_poly() for _ in range(N_POLY)]


def render(ind):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    for col, pts in ind:
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(layer).polygon(pts, fill=col)
        img = Image.alpha_composite(img, layer)
    return img.convert("RGB")


def fitness(ind):
    arr = np.asarray(render(ind), dtype=np.float32)
    return float(np.mean((arr - TARGET_ARR) ** 2))


# ---------- GA operators ----------
def tournament(pop, fits):
    idx = random.sample(range(len(pop)), TOURN)
    return pop[min(idx, key=lambda i: fits[i])]


def crossover(a, b):
    return [[tuple(p[0]), [tuple(v) for v in p[1]]]
            for p in (pa if random.random() < 0.5 else pb for pa, pb in zip(a, b))]


def mutate(ind):
    for poly in ind:
        if random.random() < P_MUT:
            col, pts = poly
            r = random.random()
            if r < 0.4:      # colour jitter
                col = tuple(int(np.clip(c + random.randint(-25, 25), 0 if i < 3 else 20,
                                        255 if i < 3 else 150)) for i, c in enumerate(col))
                poly[0] = col
            elif r < 0.9:    # move one vertex
                j = random.randrange(len(pts))
                x, y = pts[j]
                pts[j] = (int(np.clip(x + random.randint(-8, 8), 0, W)),
                          int(np.clip(y + random.randint(-8, 8), 0, H)))
            else:            # re-roll polygon
                poly[:] = rand_poly()
    if random.random() < 0.1:  # swap draw order of two polygons
        i, j = random.sample(range(len(ind)), 2)
        ind[i], ind[j] = ind[j], ind[i]
    return ind


# ---------- main loop ----------
def evolve():
    pop = [rand_individual() for _ in range(POP)]
    fits = [fitness(p) for p in pop]
    history = []
    for g in range(GENS + 1):
        order = sorted(range(POP), key=lambda i: fits[i])
        pop = [pop[i] for i in order]
        fits = [fits[i] for i in order]
        history.append(fits[0])
        if g % 150 == 0:
            print(f"gen {g:5d} | best MSE {fits[0]:9.2f} | mean MSE {np.mean(fits):9.2f}")
        if g == GENS:
            break
        new = [[[tuple(c), [tuple(v) for v in p]] for c, p in ind] for ind in pop[:ELITE]]
        while len(new) < POP:
            child = crossover(tournament(pop, fits), tournament(pop, fits))
            new.append(mutate(child))
        pop = new
        fits = [fitness(p) for p in pop]
    return pop[0], history


if __name__ == "__main__":
    best, hist = evolve()
    print(f"\nInitial best MSE : {hist[0]:.2f}")
    print(f"Final best MSE   : {hist[-1]:.2f}")
    print(f"Improvement      : {100 * (1 - hist[-1] / hist[0]):.1f}%")

    # save target | result side by side (upscaled for visibility)
    out = Image.new("RGB", (W * 2 * 4, H * 4))
    out.paste(TARGET.resize((W * 4, H * 4), Image.NEAREST), (0, 0))
    out.paste(render(best).resize((W * 4, H * 4), Image.NEAREST), (W * 4, 0))
    out.save("/mnt/user-data/outputs/ga_result.png")
    print("Saved ga_result.png (left: target, right: evolved)")

