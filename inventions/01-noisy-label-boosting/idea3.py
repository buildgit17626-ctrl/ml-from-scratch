"""Idea 3 and the final method (Dhruv): clip tightness depends on (a) whether the flagged point's
neighbours are also flagged and (b) how long it has been flagged.
- Loud among quiet neighbours  -> likely a bad label: clip, tightening over time
      delta_i = c0 * nbmed_i / (1 + t_flagged_i / tau)
- Loud among loud neighbours (>= share_cut of them flagged) -> likely real structure: no clip.
Final method = method "final": the same tightening clip with the exemption switched off.
New test: a rare REAL pocket (x0>0.85 and x1>0.85, ~2% of points, +4 std in train AND test)."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_friedman1
from run_experiment import data, corrupt

def gb(X, y, Xte, yte, method, k=3, c=3.0, c0=3.0, tau=10, share_cut=0.3,
       alpha=0.5, n_trees=200, lr=0.1, depth=3, seed=0, pocket_te=None):
    F = np.full(len(y), y.mean()); Ft = np.full(len(yte), y.mean())
    mu, sd = X.mean(0), X.std(0) + 1e-12
    nb = NearestNeighbors(n_neighbors=11).fit((X-mu)/sd).kneighbors((X-mu)/sd, return_distance=False)[:, 1:]
    counter = np.zeros(len(y), int); flagged = np.zeros(len(y), bool); tflag = np.zeros(len(y))
    for t in range(n_trees):
        r = y - F; a = np.abs(r)
        if method == "plain":
            g = r
        elif method == "huber":
            d = np.quantile(a, alpha); g = np.clip(r, -d, d)
        else:
            nbmed = np.median(a[nb], axis=1)
            counter = np.where(a > c * nbmed, counter + 1, 0)
            flagged |= counter >= k
            tflag = np.where(flagged, tflag + 1, 0)
            if method == "idea2":
                d_i = c * nbmed
                g = np.where(flagged, np.clip(r, -d_i, d_i), r)
            elif method in ("idea3", "final"):
                # final method = the tightening clip with the exemption switched off
                structure = (flagged[nb].mean(axis=1) >= share_cut) if method == "idea3" else np.zeros(len(y), bool)
                d_i = c0 * nbmed / (1 + tflag / tau)                   # tightens over time
                clip = flagged & ~structure
                g = np.where(clip, np.clip(r, -d_i, d_i), r)
        tr = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(X, g)
        F += lr * tr.predict(X); Ft += lr * tr.predict(Xte)
    rm = np.sqrt(np.mean((yte - Ft) ** 2))
    pk = np.sqrt(np.mean((yte[pocket_te] - Ft[pocket_te]) ** 2)) if pocket_te is not None and pocket_te.any() else np.nan
    return rm, pk

def get(name, seed):
    if name == "pocket":
        X, y = make_friedman1(n_samples=2000, noise=1.0, random_state=seed)
        pocket = (X[:, 0] > 0.85) & (X[:, 1] > 0.85)
        y = y + 4 * y.std() * pocket
        return X, y, pocket
    X, y = data(name, seed); return X, y, np.zeros(len(y), bool)

def one(name, kind, frac, seed):
    rng = np.random.default_rng(seed); X, y, P = get(name, seed)
    Xtr, Xte, ytr, yte, Ptr, Pte = train_test_split(X, y, P, test_size=0.25, random_state=seed)
    Xtr, _, ytr, _, Ptr, _ = train_test_split(Xtr, ytr, Ptr, test_size=0.2, random_state=seed)
    yn, _ = corrupt(ytr, frac, kind, rng)
    kw = dict(seed=seed, pocket_te=Pte)
    return name, kind, frac, {
        "plain": gb(Xtr, yn, Xte, yte, "plain", **kw),
        "huber50": gb(Xtr, yn, Xte, yte, "huber", **kw),
        "idea2_c3": gb(Xtr, yn, Xte, yte, "idea2", c=3, **kw),
        "idea2_c1": gb(Xtr, yn, Xte, yte, "idea2", c=1, **kw),
        "idea3": gb(Xtr, yn, Xte, yte, "idea3", **kw),
        "final": gb(Xtr, yn, Xte, yte, "final", **kw)}

if __name__ == "__main__":
    combos = [("friedman1","outlier",0.0),("friedman1","outlier",0.2),("friedman1","swap",0.2),
              ("diabetes","outlier",0.0),("diabetes","outlier",0.2),("diabetes","swap",0.2),
              ("pocket","outlier",0.0),("pocket","outlier",0.2)]
    jobs = [(d,k,f,s) for d,k,f in combos for s in range(1,9)]
    res = Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs)
    for d,k,f in combos:
        rows = [o for a,b,c_,o in res if (a,b,c_)==(d,k,f)]
        lab = "clean" if f==0 else f"{k} 20%"
        line = f"{d:9} {lab:12}"
        for m in rows[0]:
            v = np.array([o[m] for o in rows])
            line += f"  {m} {v[:,0].mean():.3f}" + (f" (pocket {np.nanmean(v[:,1]):.2f})" if d=="pocket" else "")
        print(line)
