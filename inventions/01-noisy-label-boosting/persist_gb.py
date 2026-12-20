"""
Phase 1 invention sprint: gradient boosting on noisy labels.

Failure:   plain (squared-loss) boosting overfits wrong labels.
Mechanism: late trees fit residuals that come mostly from wrong labels,
           because squared loss makes the most-wrong points the loudest,
           and wrong labels stay wrong while clean points get fitted.
Change:    "persistence flag" (Dhruv's ideas a + b joined): a point whose
           |residual| stays much bigger than its neighbours' for m rounds
           in a row gets its residual multiplied by w < 1.

Methods compared (all share the same boosting loop and weak learner):
  plain           squared loss
  huber           Huber pseudo-residuals, delta = 90th pct of |r| (strong baseline)
  persist_nb      persistence flag vs. k nearest neighbours (the invention)
  persist_global  persistence flag vs. global top-q |r| (ablation: are neighbours needed?)
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors


def boost(X, y, Xte, yte, method, n_trees=200, lr=0.1, depth=3,
          k_start=10, m=5, c=3.0, w=0.3, n_nb=10, q=0.10,
          noisy_mask=None, Xval=None, yval=None, seed=0):
    n = len(y)
    F = np.full(n, y.mean())
    Fte = np.full(len(yte), y.mean())
    Fval = None if Xval is None else np.full(len(yval), y.mean())
    counter = np.zeros(n, dtype=int)
    flagged = np.zeros(n, dtype=bool)

    if method == "persist_nb":
        # neighbours on standardised features, excluding the point itself
        mu, sd = X.mean(0), X.std(0) + 1e-12
        nn = NearestNeighbors(n_neighbors=n_nb + 1).fit((X - mu) / sd)
        nb_idx = nn.kneighbors((X - mu) / sd, return_distance=False)[:, 1:]

    log = {"test_rmse": [], "val_mae": [], "noisy_share": []}
    for t in range(n_trees):
        r = y - F                                   # residual = label - prediction
        a = np.abs(r)
        if noisy_mask is not None and noisy_mask.any():
            log["noisy_share"].append(a[noisy_mask].sum() / a.sum())

        if method == "plain":
            g = r
        elif method == "huber":
            delta = np.quantile(a, 0.9)
            g = np.clip(r, -delta, delta)
        elif method in ("persist_nb", "persist_global"):
            if t >= k_start:
                if method == "persist_nb":
                    loud = a > c * np.median(a[nb_idx], axis=1)
                else:
                    loud = a >= np.quantile(a, 1 - q)
                counter = np.where(loud, counter + 1, 0)
                flagged = counter >= m
            g = np.where(flagged, w * r, r)
        else:
            raise ValueError(method)

        tree = DecisionTreeRegressor(max_depth=depth, random_state=seed).fit(X, g)
        F += lr * tree.predict(X)
        Fte += lr * tree.predict(Xte)
        log["test_rmse"].append(np.sqrt(np.mean((yte - Fte) ** 2)))
        if Fval is not None:
            Fval += lr * tree.predict(Xval)
            log["val_mae"].append(np.mean(np.abs(yval - Fval)))

    log["flagged"] = flagged
    return log
