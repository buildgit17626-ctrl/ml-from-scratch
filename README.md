# ml-from-scratch

Machine learning models written by hand in NumPy, one at a time, before I use the library version.

Each build has three rules:

1. No ML library for the model itself. NumPy only (scikit-learn is used just to load data and compare).
2. Every gradient is checked against a numerical estimate (centred finite differences) before training.
3. Every result is reported on a held-out test set, with the numbers in this README.

This is part of a 15-week learning plan (Dec 2026 to Mar 2027) that goes from core ML to transformers, efficient inference and AI security.

## Builds

| Phase | Build | Check | Result |
|---|---|---|---|
| 1 | [Softmax regression with L2](phase1/softmax_regression.py) | Gradient check, worst relative error 1.1e-10 | 95.0% test accuracy on scikit-learn digits (loss 2.303 to 0.305 in 300 steps) |

More builds will be added as they are finished: gradient boosting, micrograd, a GPT trained from scratch, and others.

## Run

```bash
pip install numpy scikit-learn
python phase1/softmax_regression.py
```

Each file prints its own checks, so you can see it working.

## Notes

- `softmax_regression.py`: stable softmax (row max subtracted), cross-entropy loss with an L2 penalty, the gradient `X.T @ (P - Y) / n + lam * W`, and plain gradient descent.
