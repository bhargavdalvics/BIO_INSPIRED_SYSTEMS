"""Binary Cuckoo Search (CS) for ML feature selection.

Nest      : continuous vector x in R^d  ->  binary mask via sigmoid(x) > rand
Fitness   : 0.99 * CV error  +  0.01 * (selected / total features)   (minimise)
Levy flight   : global exploration around the best nest
Abandonment   : fraction pa of worst nests replaced by biased random walks
Evaluation: KNN classifier, 5-fold CV on the training split only;
            the final mask is scored once on an untouched test split.
"""
import time
import numpy as np
from math import gamma, pi, sin
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

# ------------------------------------------------------------------ data + model
data = load_breast_cancer()
X, y, names = data.data, data.target, data.feature_names
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
D = X.shape[1]


def make_model():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))


_cache = {}


def fitness(mask):
    key = mask.tobytes()
    if key in _cache:
        return _cache[key]
    if mask.sum() == 0:
        f = 1.0
    else:
        acc = cross_val_score(make_model(), X_tr[:, mask], y_tr, cv=5).mean()
        f = 0.99 * (1 - acc) + 0.01 * mask.sum() / D
    _cache[key] = f
    return f


# ------------------------------------------------------------------ cuckoo search
def levy(size, beta=1.5):
    """Mantegna's algorithm for Levy-stable step lengths."""
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) /
             (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u, v = rng.normal(0, sigma, size), rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def to_mask(x):
    return rng.random(D) < 1 / (1 + np.exp(-x))          # sigmoid transfer


def cuckoo_search(n_nests=20, iters=30, pa=0.25, alpha=0.5):
    nests = rng.uniform(-2, 2, (n_nests, D))
    masks = np.array([to_mask(x) for x in nests])
    fit = np.array([fitness(m) for m in masks])
    hist = []

    for it in range(iters + 1):
        b = np.argmin(fit)
        best_x, best_m = nests[b].copy(), masks[b].copy()
        hist.append(fit[b])
        if it % 5 == 0:
            acc = 1 - (fit[b] - 0.01 * best_m.sum() / D) / 0.99
            print(f"iter {it:3d} | best fitness {fit[b]:.4f} | features {best_m.sum():2d}/{D} "
                  f"| CV acc {acc:.4f}")
        if it == iters:
            break

        # 1) Levy flight: every cuckoo lays an egg in a new nest, greedy replacement
        for i in range(n_nests):
            new_x = nests[i] + alpha * levy(D) * (nests[i] - best_x)
            new_x = np.clip(new_x, -6, 6)
            new_m = to_mask(new_x)
            f = fitness(new_m)
            if f < fit[i]:
                nests[i], masks[i], fit[i] = new_x, new_m, f

        # 2) host discovers alien eggs: abandon a fraction pa of nests
        for i in range(n_nests):
            if rng.random() < pa:
                j, k = rng.choice(n_nests, 2, replace=False)
                new_x = np.clip(nests[i] + rng.random() * (nests[j] - nests[k]), -6, 6)
                new_m = to_mask(new_x)
                f = fitness(new_m)
                if f < fit[i]:
                    nests[i], masks[i], fit[i] = new_x, new_m, f

    b = np.argmin(fit)
    return masks[b], hist


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    print(f"Dataset: breast cancer | {X.shape[0]} samples | {D} features | "
          f"train {len(y_tr)} / test {len(y_te)}\n")
    t0 = time.time()
    mask, hist = cuckoo_search()
    print(f"\nSearch time: {time.time() - t0:.1f}s | unique masks evaluated: {len(_cache)}")

    all_mask = np.ones(D, dtype=bool)
    rows = []
    for label, m in (("All features", all_mask), ("Cuckoo Search mask", mask)):
        model = make_model().fit(X_tr[:, m], y_tr)
        rows.append((label, m.sum(), model.score(X_te[:, m], y_te)))

    print(f"\n{'Feature set':<22}{'#Features':>10}{'Test accuracy':>15}")
    for label, n, acc in rows:
        print(f"{label:<22}{n:>10}{acc:>15.4f}")

    print(f"\nFeature reduction: {100 * (1 - mask.sum() / D):.1f}%")
    print("\nSelected mask :", "".join(map(str, mask.astype(int))))
    print("Selected features:")
    for n in names[mask]:
        print("  -", n)