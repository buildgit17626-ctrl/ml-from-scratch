"""Idea 2 (Dhruv): watch from round 0; if a point stays far less fitted than its
neighbours for k rounds in a row, flag it and Huber-clip only that point at
delta_i = c * (median |residual| of its neighbours). Unflagged points: squared loss."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from run_experiment import data, corrupt

def gb(X, y, Xte, yte, method, k=3, c=3.0, alpha=0.5, n_trees=200, lr=0.1, depth=3, seed=0):
    F = np.full(len(y), y.mean()); Ft = np.full(len(yte), y.mean())
    mu, sd = X.mean(0), X.std(0) + 1e-12
    nb = NearestNeighbors(n_neighbors=11).fit((X-mu)/sd).kneighbors((X-mu)/sd, return_distance=False)[:, 1:]
    counter = np.zeros(len(y), int); flagged = np.zeros(len(y), bool)
    for t in range(n_trees):
        r = y - F; a = np.abs(r)
        if method == "plain":
            g = r
        elif method == "huber":
            d = np.quantile(a, alpha); g = np.clip(r, -d, d)
        elif method == "flag_huber":
            nbmed = np.median(a[nb], axis=1)
            counter = np.where(a > c * nbmed, counter + 1, 0)
            flagged |= counter >= k                      # once flagged, stays flagged
            d_i = c * nbmed
            g = np.where(flagged, np.clip(r, -d_i, d_i), r)
        tr = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(X, g)
        F += lr * tr.predict(X); Ft += lr * tr.predict(Xte)
    return np.sqrt(np.mean((yte - Ft) ** 2))

def one(name, kind, frac, seed):
    rng = np.random.default_rng(seed); X, y = data(name, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    Xtr, _, ytr, _ = train_test_split(Xtr, ytr, test_size=0.2, random_state=seed)
    yn, _ = corrupt(ytr, frac, kind, rng)
    out = {"plain": gb(Xtr, yn, Xte, yte, "plain", seed=seed),
           "huber50": gb(Xtr, yn, Xte, yte, "huber", seed=seed)}
    for k in [1, 3, 5, 10]:
        out[f"idea2_k{k}"] = gb(Xtr, yn, Xte, yte, "flag_huber", k=k, seed=seed)
    return name, kind, frac, out

if __name__ == "__main__":
    jobs = [(d, kd, f, s) for d in ["friedman1", "diabetes"] for kd in ["outlier", "swap"]
            for f in [0.0, 0.2] for s in range(1, 9)]
    res = Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs)
    rng = np.random.default_rng(0)
    for d in ["friedman1", "diabetes"]:
        for kd in ["outlier", "swap"]:
            for f in [0.0, 0.2]:
                if f == 0.0 and kd == "swap": continue
                rows = [o for a, b, c_, o in res if a == d and b == kd and c_ == f]
                m = {key: np.mean([o[key] for o in rows]) for key in rows[0]}
                best = min([x for x in m if x.startswith("idea2")], key=m.get)
                imp = np.array([100 * (o["huber50"] - o[best]) / o["huber50"] for o in rows])
                bs = [rng.choice(imp, len(imp)).mean() for _ in range(5000)]
                lab = "clean" if f == 0 else f"{kd} 20%"
                print(f"{d:9} {lab:12} " + "  ".join(f"{x} {v:.3f}" for x, v in m.items())
                      + f"  | best idea2 ({best}) vs huber50: {imp.mean():+.1f}% [{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}]")
