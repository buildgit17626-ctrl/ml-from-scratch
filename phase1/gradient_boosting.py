"""
Gradient boosting regressor from scratch (squared error).
Phase 1 build. Fill in every TODO yourself; run the file after each step.

The idea, in the order the code follows it:
  1. Start every prediction at the average of y.
  2. Residuals = y - prediction  (the sign is the direction each prediction should move).
  3. Fit a small tree to the RESIDUALS (not to y).
  4. prediction += learning_rate * tree's answer.
  5. Repeat 2-4.

Shapes:  X: (n, d)   y: (n,)   r: (n,) residuals
A tree is stored as nested dicts:
  leaf:   {"value": 3.2}
  split:  {"feature": 0, "threshold": 1200.0, "left": <tree>, "right": <tree>}
          left means  X[:, feature] < threshold
"""
import numpy as np


# ---------- Step 1: find the best single question ----------
def best_split(X, r, min_samples_leaf=1):
    """Try every feature and every cut point; return (feature, threshold, error).
    This is the table you did by hand: sort by the feature, cut between neighbours,
    each side predicts its own average, add up the leftover squared error, keep the lowest.

    Hints:
      - order = np.argsort(X[:, f]) sorts the rows by feature f; use it on X[:, f] and r.
      - cut i means: left = first i rows, right = the rest.
      - skip a cut if the two neighbouring values are equal (you can't separate them).
      - each side needs at least min_samples_leaf rows.
      - threshold = halfway between the two neighbouring values.
      - start "best" as (None, None, error with no split at all).
    If no cut beats "no split", return feature None.
    """
    best = (None, None, np.sum((r - r.mean()) ** 2))
    # TODO: loop over features, then over cut points

    # Traverse every  feature
    for f in range(X.shape[1]):
      order=np.argsort(X[:,f])
      xs=X[order,f]
      rs=r[order]
      for i in range(min_samples_leaf, len(rs)-min_samples_leaf+1):
        if xs[i]==xs[i-1]:
          continue
        left=rs[:i]
        right=rs[i:]
        error1=np.sum((left-left.mean())**2)
        error2=np.sum((right-right.mean())**2)

        summ=error1+error2
        if summ<best[2]:
          best=(f,(xs[i-1]+xs[i])/2,summ)

    return best


# ---------- Step 2: grow a tree by asking questions again and again ----------
def build_tree(X, r, depth, max_depth, min_samples_leaf):
    """Recursive. Stop and return a leaf {"value": average of r} when:
      - depth == max_depth, or
      - there are too few rows to split (fewer than 2 * min_samples_leaf), or
      - best_split found nothing (feature is None).
    Otherwise split the rows with  mask = X[:, f] < threshold  and build the left and
    right subtrees from X[mask], r[mask] and X[~mask], r[~mask], with depth + 1.
    """
    # TODO

    if depth==max_depth or len(r)<2*min_samples_leaf:
      return {"value": np.mean(r)}
    f,threshold,_=best_split(X,r,min_samples_leaf)
    if f is None:
      return {"value": np.mean(r)}

    mask=X[:,f]<threshold
    left=build_tree(X[mask],r[mask],depth+1,max_depth,min_samples_leaf)
    right=build_tree(X[~mask],r[~mask],depth+1,max_depth,min_samples_leaf)
    return {"feature": f, "threshold": threshold, "left": left, "right": right}
    
    raise NotImplementedError


def predict_one(tree, x):
    """Walk down from the top: go left if x[feature] < threshold, else right, until a leaf."""
    # TODO
    if tree.get("value")!=None:
      return tree.get("value")
    
    if x[tree.get("feature")]<tree.get("threshold"):
      return predict_one(tree.get("left"),x)
    else:
      return predict_one(tree.get("right"),x)
    raise NotImplementedError


def predict_tree(tree, X):
    return np.array([predict_one(tree, x) for x in X])


# ---------- Step 3: the boosting loop ----------
def fit(X, y, n_trees=100, lr=0.1, max_depth=3, min_samples_leaf=1):
    """Return (F0, trees, train_losses).
    F0 = average of y. F = an array of F0 for every row.
    Each round: r = y - F, tree = build_tree(...), F = F + lr * predict_tree(tree, X),
    save the tree and the training MSE.
    """
    # TODO
    # Initially, we are  just filling with F0
    F0=y.mean()
    trees=[]
    losses=[]
    F=np.full(y.shape,F0)
    
    for i in range(n_trees):
      r=y-F
      tree=build_tree(X,r,0,max_depth,min_samples_leaf)
      trees.append(tree)
      F+=lr*predict_tree(tree,X)
      loss=np.mean((F-y)**2)
      losses.append(loss)
     
    return F0, trees, losses
    raise NotImplementedError


def predict(F0, trees, X, lr=0.1):
    """F0 + lr * (sum of every tree's answer)."""
    # TODO 
    ans=F0+lr*sum(predict_tree(t,X) for t in trees)
    
    return ans

    raise NotImplementedError


if __name__ == "__main__":
    # Checkpoint A: your hand-worked example from the lesson
    Xh = np.array([[600.0], [900.0], [1500.0]])
    rh = np.array([-6.0, -2.0, 8.0])
    print("best split:", best_split(Xh, rh))   # want (0, 1200.0, 8.0)

    # Checkpoint B: the training error must fall every round
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    F0, trees, losses = fit(Xtr, ytr)
    print(f"train MSE: first {losses[0]:.1f}, last {losses[-1]:.1f}")   # last should be much lower

    # Checkpoint C: within 2% of scikit-learn with the same settings
    from sklearn.ensemble import GradientBoostingRegressor
    mine = np.mean((predict(F0, trees, Xte) - yte) ** 2)
    sk = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3,
                                   random_state=0).fit(Xtr, ytr)
    theirs = np.mean((sk.predict(Xte) - yte) ** 2)
    print(f"test MSE: mine {mine:.1f}, sklearn {theirs:.1f}, ratio {mine / theirs:.4f}")  # want <= 1.02
