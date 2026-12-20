"""Beat Huber?
A  huber_mad : classic Huber, delta = 1.345 * MAD/0.6745 of residuals (robust noise scale)
B  local_med : clip each residual around its neighbours' MEDIAN residual, width from the
               neighbours' robust spread: g_i = m_i + clip(r_i - m_i, +-1.345*s_i)
               (real pocket -> neighbours share the offset -> pull kept; lone bad label -> clipped)"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from idea3 import get, corrupt

def gb(X, y, Xte, yte, method, n_nb=10, n_trees=200, lr=0.1, depth=3, seed=0, pocket_te=None):
    F = np.full(len(y), y.mean()); Ft = np.full(len(yte), y.mean())
    mu, sd = X.mean(0), X.std(0) + 1e-12
    nb = NearestNeighbors(n_neighbors=n_nb + 1).fit((X-mu)/sd).kneighbors((X-mu)/sd, return_distance=False)  # includes self
    for t in range(n_trees):
        r = y - F
        if method == "plain":
            g = r
        elif method == "huber50":
            d = np.quantile(np.abs(r), 0.5); g = np.clip(r, -d, d)
        elif method == "huber_mad":
            s = np.median(np.abs(r - np.median(r))) / 0.6745
            d = 1.345 * s; g = np.clip(r, -d, d)
        elif method == "local_med":
            R = r[nb]; m = np.median(R, axis=1)
            s = np.median(np.abs(R - m[:, None]), axis=1) / 0.6745
            d = 1.345 * s + 1e-12
            g = m + np.clip(r - m, -d, d)
        tr = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(X, g)
        F += lr * tr.predict(X); Ft += lr * tr.predict(Xte)
    rm = np.sqrt(np.mean((yte - Ft) ** 2))
    pk = np.sqrt(np.mean((yte[pocket_te] - Ft[pocket_te]) ** 2)) if pocket_te is not None and pocket_te.any() else np.nan
    return rm, pk

def one(name, kind, frac, seed):
    rng = np.random.default_rng(seed); X, y, P = get(name, seed)
    Xtr, Xte, ytr, yte, Ptr, Pte = train_test_split(X, y, P, test_size=0.25, random_state=seed)
    Xtr, _, ytr, _, Ptr, _ = train_test_split(Xtr, ytr, Ptr, test_size=0.2, random_state=seed)
    yn, _ = corrupt(ytr, frac, kind, rng)
    kw = dict(seed=seed, pocket_te=Pte)
    out = {m: gb(Xtr, yn, Xte, yte, m, **kw) for m in ["plain", "huber50", "huber_mad", "local_med"]}
    out["local_med20"] = gb(Xtr, yn, Xte, yte, "local_med", n_nb=20, **kw)
    return name, kind, frac, out

if __name__ == "__main__":
    combos = [("friedman1","outlier",0.0),("friedman1","outlier",0.2),("friedman1","outlier",0.3),("friedman1","swap",0.2),
              ("diabetes","outlier",0.0),("diabetes","outlier",0.2),("diabetes","swap",0.2),
              ("pocket","outlier",0.0),("pocket","outlier",0.2)]
    jobs = [(d,k,f,s) for d,k,f in combos for s in range(1,9)]
    res = Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs)
    rng = np.random.default_rng(0)
    for d,k,f in combos:
        rows = [o for a,b,c_,o in res if (a,b,c_)==(d,k,f)]
        lab = "clean" if f==0 else f"{k} {int(f*100)}%"
        line = f"{d:9} {lab:12}"
        for m in rows[0]:
            v = np.array([o[m] for o in rows])
            line += f" {m} {v[:,0].mean():.3f}" + (f"(pk {np.nanmean(v[:,1]):.1f})" if d=="pocket" else "")
        for m in ["huber_mad","local_med","local_med20"]:
            imp = np.array([100*(o["huber50"][0]-o[m][0])/o["huber50"][0] for o in rows])
            bs = [rng.choice(imp,len(imp)).mean() for _ in range(3000)]
            line += f" | {m} vs H50 {imp.mean():+.1f}%[{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}]"
        print(line)
