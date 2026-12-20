# Invention sprint 1: boosting on noisy labels

**Failure.** Plain gradient boosting learns wrong labels. On Friedman1, test RMSE goes from 1.33 (clean labels) to 3.95 when 20% of training labels are mistyped outliers.

**Mechanism.** Under squared loss, a point's pull is its residual, so the most wrong points pull hardest. Measured share of total |residual| coming from the bad labels: 0.58 at round 1, 0.72 at round 50, 0.66 at round 200. They are loud from the first tree, not only late in training.

**Final method: persistence-tightened clipping.** From round 0, flag a point once its |residual| has been more than 3× the median |residual| of its 10 nearest neighbours for 3 rounds in a row. Clip a flagged point's pull to ±δ, with δ = 3 × neighbours' median |residual| / (1 + rounds flagged / 10). Unflagged points keep squared loss.

**Result (test RMSE, 8 seeds, lower is better).**

| Data | Plain | Huber (median cutoff) | Tukey biweight | Final method |
|---|---|---|---|---|
| Friedman1 clean | 1.33 | 1.55 | 1.48 | 1.50 |
| Friedman1, 20% outliers | 3.95 | 1.62 | 1.47 | 1.88 |
| Friedman1, 20% swapped | 2.00 | 1.72 | 1.55 | 1.71 |
| Diabetes clean | 63.9 | 59.8 | 62.1 | 62.3 |
| Diabetes, 20% outliers | 108.4 | 64.8 | 63.4 | 67.9 |

The final method beats plain boosting by 37–52% on outliers, but tuned Huber beats it by 5–16%. Tukey biweight does best on Friedman1.

**Rare real groups.** On Friedman1 with a real high-value pocket (about 2% of points), every robust loss erased it: pocket error 13.4–15.4 vs 5.9 for plain boosting. Neighbour-relative clipping with a loose clip (`idea2.py`, c = 3) kept it at 5.2 (clean) and 8.2 (20% outliers). That pocket was built for the test, so this needs a real dataset before any claim.

**Where it went wrong.** A weak Huber baseline first made v1 look 35% better than Huber. v1 waited 15 rounds before acting. The v3 "neighbours loud too means real" exemption used a 30% threshold, close to the 20% noise rate, so it protected bunched bad labels. A neighbour-median clipping idea missed its prediction by 36–66%.

**Next question.** Can a loss give Tukey-level protection without erasing real rare groups?

## Files

| File | What it runs |
|---|---|
| `persist_gb.py`, `run_experiment.py`, `analyse.py` | v1 (wait, then scale the pull of persistent loud points) vs plain and Huber-90, with bootstrap intervals |
| `huber_check.py` | Huber with 50th, 70th and 90th percentile cutoffs |
| `idea2.py` | v2: flag from round 0, Huber-clip only flagged points |
| `idea3.py` | v3 (with the exemption) and the final method, plus the real-pocket test |
| `idea4.py` | Huber with a robust noise scale; clipping around the neighbours' median |
| `idea5.py` | Tukey biweight |

```bash
pip install numpy scikit-learn joblib
cd inventions/01-noisy-label-boosting
python run_experiment.py && python analyse.py
python huber_check.py
python idea2.py
python idea3.py
python idea4.py
python idea5.py
```

**Note on the repo's NumPy-only rule.** This is experiment code, not a from-scratch build. The boosting loop, losses and flag rules are NumPy, but the weak learner is scikit-learn's depth-3 `DecisionTreeRegressor` (and `NearestNeighbors` for the neighbour lists), because these experiments fit about 2,000 models. The plain loop matches scikit-learn's `GradientBoostingRegressor` (test RMSE 1.348 vs 1.350). The from-scratch tree is in [`phase1/gradient_boosting.py`](../../phase1/gradient_boosting.py).
