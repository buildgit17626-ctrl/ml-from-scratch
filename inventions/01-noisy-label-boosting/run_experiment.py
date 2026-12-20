import json, sys, time
import numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import make_friedman1, load_diabetes
from sklearn.model_selection import train_test_split
from persist_gb import boost

METHODS = ["plain", "huber", "persist_nb", "persist_global"]
NOISE = [0.0, 0.1, 0.2, 0.3]
SEEDS = list(range(1, 9))            # seed 0 is never used for results


def data(name, seed):
    if name == "friedman1":
        X, y = make_friedman1(n_samples=2000, noise=1.0, random_state=seed)
    else:
        X, y = load_diabetes(return_X_y=True)
    return X, y


def corrupt(y, frac, kind, rng):
    y = y.copy()
    n = len(y)
    idx = rng.choice(n, int(round(frac * n)), replace=False)
    mask = np.zeros(n, bool); mask[idx] = True
    if kind == "outlier":       # mistyped labels: big jump up or down
        y[idx] += rng.choice([-1, 1], len(idx)) * rng.uniform(3, 6, len(idx)) * y.std()
    else:                       # swapped labels: someone else's label
        y[idx] = rng.permutation(y)[: len(idx)]
    return y, mask


def one(name, kind, frac, seed):
    rng = np.random.default_rng(seed)
    X, y = data(name, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    Xtr, Xval, ytr, yval = train_test_split(Xtr, ytr, test_size=0.2, random_state=seed)
    ytr_n, mask = corrupt(ytr, frac, kind, rng)          # train labels noisy
    yval_n, _ = corrupt(yval, frac, kind, rng)           # val labels noisy too (realistic)
    out = {}
    for mth in METHODS:
        lg = boost(Xtr, ytr_n, Xte, yte, mth, noisy_mask=mask,
                   Xval=Xval, yval=yval_n, seed=seed)
        te = np.array(lg["test_rmse"])
        es = int(np.argmin(lg["val_mae"]))               # early stop on noisy val
        fl = lg["flagged"]
        out[mth] = dict(final=te[-1], early=te[es], oracle=te.min(),
                        curve=te.tolist(), share=lg["noisy_share"],
                        prec=float((fl & mask).sum() / max(fl.sum(), 1)),
                        rec=float((fl & mask).sum() / max(mask.sum(), 1)),
                        n_flag=int(fl.sum()))
    return dict(name=name, kind=kind, frac=frac, seed=seed, res=out)


if __name__ == "__main__":
    jobs = [(d, k, f, s) for d in ["friedman1", "diabetes"] for k in ["outlier", "swap"]
            for f in NOISE for s in SEEDS]
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        jobs = jobs[:2]
    t = time.time()
    res = Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs)
    json.dump(res, open("results.json", "w"))
    print(f"{len(jobs)} runs in {time.time() - t:.0f}s")
