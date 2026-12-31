# ml-from-scratch

Machine learning models written by hand, one at a time, before I use the library version.

Each build has three rules:

1. The core idea of each build is written by hand. Other libraries (scikit-learn, PyTorch and others) are allowed for the rest, such as loading data, weak learners in experiments, and comparisons. Each file says which parts come from a library.
2. Every gradient is checked against a numerical estimate (centred finite differences) before training.
3. Every result is reported on a held-out test set, with the numbers in this README.

This is part of a 15-week learning plan (Dec 2026 to Mar 2027) that goes from core ML to transformers, efficient inference and AI security.

## Builds

| Phase | Build | Check | Result |
|---|---|---|---|
| 1 | [Softmax regression with L2](phase1/softmax_regression.py) | Gradient check, worst relative error 1.1e-10 | 95.0% test accuracy on scikit-learn digits (loss 2.303 to 0.305 in 300 steps) |
| 1 | [Gradient boosting regressor](phase1/gradient_boosting.py) | Best split matches a hand-worked example; training MSE falls every round | Test MSE 4076.7 vs scikit-learn's 4072.0 on the diabetes dataset (ratio 1.001; 100 trees, depth 3, learning rate 0.1) |
| 1 | [PCA via SVD and k-means](phase1/pca_kmeans.py) | PCA ratios and components match scikit-learn (largest component difference 3.5e-15, up to sign); k-means cost never rises | Digits: 10 components keep 73.8% of variance (rebuild MSE 4.91). Iris k=3, k-means++ best of 10: cost 78.851, same as scikit-learn |
| 1 | [Kaggle tabular end to end](phase1/kaggle_attrition.ipynb) | Stratified 5-fold CV with all preprocessing inside the folds; model chosen by CV, not by public score | Playground S6E12 employee attrition: LightGBM CV AUC 0.8348, public leaderboard 0.83637 (logistic regression 0.8309, random forest 0.8282, XGBoost 0.8346) |

More builds will be added as they are finished: micrograd, a GPT trained from scratch, and others.

## Inventions

Each phase ends with an invention sprint: find a failure in my own build, measure its cause, design a change aimed at that cause, predict the result, then test it against the strongest baseline. Negative results count.

| Phase | Sprint | Result |
|---|---|---|
| 1 | [Boosting on noisy labels](inventions/01-noisy-label-boosting/) | Persistence-tightened clipping cuts test RMSE 37–52% vs plain boosting at 20% bad labels, but tuned Huber still beats it by 5–16%. Neighbour-relative clipping was the only method that kept a real rare group intact (pocket error 5.2 vs 13.6 for Huber). |

## Research pilots

Small, quick experiments on language models. These are separate from the hand-written builds above: they were coded and run with an AI assistant, and each page says so.

| Pilot | Question | Result |
|---|---|---|
| [Instruction fade](pilots/instruction-fade/) | Does a small model forget an early rule suddenly? | A yes/no score halves between 6 and 12 unrelated exchanges (39/40 to 19/40), but the underlying probability slides from 0.66 to 0.45 and never reaches the no-rule level of about 0 |
| [One-word trap](pilots/time-word-trap/) | Why did a model answer with a timestamp when the right fact was in its note? | The word "time" looks like the trigger: 20/20 correct with "meeting style", 12/20 with "meeting time", same notes |
| [Hidden states and failures](pilots/hidden-state-failures/) | Do a model's hidden states show why its code fails? | No evidence of it: a control using only the task prompt predicted failure just as well (AUC 0.68 both) |

## Quantum computing

Separate from the hand-written builds above: this one was written with the help of an AI assistant, and its page says so.

| Project | Question | Result |
|---|---|---|
| [Clifford+T simulator](quantum/clifford-t-simulator/) (C++) | How much more work does one extra T gate cost an ordinary computer? | Matches exact answers on 2,320 random circuits. Samples grow by 1.168 times per T gate (theory 1.172), and running time by about 1.2 times |

## Run

```bash
pip install numpy scikit-learn
python phase1/softmax_regression.py
python phase1/gradient_boosting.py
python phase1/pca_kmeans.py
```

Each file prints its own checks, so you can see it working.

## Notes

- `softmax_regression.py`: stable softmax (row max subtracted), cross-entropy loss with an L2 penalty, the gradient `X.T @ (P - Y) / n + lam * W`, and plain gradient descent.
- `gradient_boosting.py`: regression trees grown by trying every cut point on every feature, then boosting: each tree is fitted to the residuals `y - F` (the negative gradient of squared error) and added with a learning rate.
- `kaggle_attrition.ipynb`: a leak-free scikit-learn pipeline (imputing, scaling and encoding inside each fold), stratified 5-fold CV, logistic regression, random forest, histogram gradient boosting, XGBoost and LightGBM grids, and the final refit on all rows. The model is picked by CV score, and the public score only confirms it.
- `pca_kmeans.py`: PCA from the SVD of the centred data (variance along each direction = S**2 / n), projection and rebuild; k-means as assign-to-nearest then move-to-mean, k-means++ starts, and best of several runs. Includes a bad start that gets stuck at cost 101 when 1.5 is possible.
