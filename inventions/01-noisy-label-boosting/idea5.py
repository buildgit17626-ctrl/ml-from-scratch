"""Tukey biweight boosting: pull = r*(1-(r/(c*s))^2)^2 if |r|<c*s else 0  (c=4.685, s = MAD/0.6745)
Huber keeps pulling bad labels at strength delta forever; Tukey's pull falls to zero for huge errors."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from idea3 import get, corrupt

def gb(X, y, Xte, yte, method, c=4.685, warm=0, n_trees=200, lr=0.1, depth=3, seed=0, pocket_te=None):
    F = np.full(len(y), np.median(y) if method != "huber50" else y.mean()); Ft = np.full(len(yte), F[0])
    for t in range(n_trees):
        r = y - F
        if method == "huber50" or (method == "tukey" and t < warm):
            d = np.quantile(np.abs(r), 0.5); g = np.clip(r, -d, d)
        else:
            s = np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-12
            u = r / (c * s); g = np.where(np.abs(u) < 1, r * (1 - u**2) ** 2, 0.0)
        tr = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(X, g)
        F += lr * tr.predict(X); Ft += lr * tr.predict(Xte)
    rm = np.sqrt(np.mean((yte - Ft) ** 2))
    pk = np.sqrt(np.mean((yte[pocket_te] - Ft[pocket_te]) ** 2)) if pocket_te is not None and pocket_te.any() else np.nan
    return rm, pk

def one(name, kind, frac, seed):
    rng = np.random.default_rng(seed); X, y, P = get(name, seed)
    Xtr, Xte, ytr, yte, Ptr, Pte = train_test_split(X, y, P, test_size=0.25, random_state=seed)
    Xtr, _, ytr, _, Ptr, _ = train_test_split(Xtr, ytr, Ptr, test_size=0.2, random_state=seed)
    yn, _ = corrupt(ytr, frac, kind, rng); kw = dict(seed=seed, pocket_te=Pte)
    return name, kind, frac, {"huber50": gb(Xtr,yn,Xte,yte,"huber50",**kw),
                              "tukey": gb(Xtr,yn,Xte,yte,"tukey",**kw),
                              "huber_then_tukey": gb(Xtr,yn,Xte,yte,"tukey",warm=20,**kw)}

if __name__ == "__main__":
    combos = [("friedman1","outlier",0.0),("friedman1","outlier",0.2),("friedman1","outlier",0.3),("friedman1","swap",0.2),
              ("diabetes","outlier",0.0),("diabetes","outlier",0.2),("diabetes","swap",0.2),
              ("pocket","outlier",0.0),("pocket","outlier",0.2)]
    res = Parallel(n_jobs=2)(delayed(one)(d,k,f,s) for d,k,f in combos for s in range(1,9))
    rng = np.random.default_rng(0)
    for d,k,f in combos:
        rows = [o for a,b,c_,o in res if (a,b,c_)==(d,k,f)]
        line = f"{d:9} {'clean' if f==0 else f'{k} {int(f*100)}%':12}"
        for m in rows[0]:
            v = np.array([o[m] for o in rows]); line += f" {m} {v[:,0].mean():.3f}" + (f"(pk {np.nanmean(v[:,1]):.1f})" if d=="pocket" else "")
        for m in ["tukey","huber_then_tukey"]:
            imp = np.array([100*(o["huber50"][0]-o[m][0])/o["huber50"][0] for o in rows])
            bs=[rng.choice(imp,len(imp)).mean() for _ in range(3000)]
            line += f" | {m} vs H50 {imp.mean():+.1f}%[{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}]"
        print(line)
