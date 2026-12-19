"""
Build: PCA via SVD and k-means, from scratch in NumPy.

Rules (same as the other builds):
  - NumPy only for the models. scikit-learn is used only to load data and compare.
  - Fill in every TODO. Don't change the function names or what they return.
  - Run the file after each part. Each checkpoint prints what you got and what
    it should be. A part that isn't filled in yet stops the run with a message.

"""

import numpy as np
from sklearn.datasets import load_digits, load_iris
from sklearn.decomposition import PCA as SkPCA
from sklearn.cluster import KMeans as SkKMeans


# =============================================================================
# PART A: PCA via SVD
# =============================================================================

def pca_fit(X, k):
    """
    X: (n, d) data. k: how many components to keep.
    Returns:
      mean        (d,)    column means
      components  (k, d)  each ROW is one principal direction (length 1)
      variances   (k,)    spread of the data along each kept direction
      ratio       (k,)    each kept variance / TOTAL variance of all directions
    """
    # TODO 1: centre X (subtract the mean of each column).
    #   Hint: X.mean(axis=0) gives one mean per column.
    Xc=X-X.mean(axis=0)
    # TODO 2: SVD of the centred data.
    #   Hint: U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    #   The rows of Vt are the principal directions, biggest spread first.
    U,S,Vt=np.linalg.svd(Xc,full_matrices=False)

    # TODO 3: variances along every direction.
    #   Hint: in the lesson, 6**2 / 4 = 9 and 2**2 / 4 = 1. Divide by n.
    #   (scikit-learn divides by n - 1, so its raw variances differ slightly,
    #    but the RATIOS are identical, and the ratios are what we compare.)
    variances=S**2/X.shape[0]
    # TODO 4: keep the first k directions and variances; ratio uses the

    #   total over ALL directions, not just the kept ones.
    components=Vt[:k]
    ratio=variances[:k]/variances.sum()
    return X.mean(axis=0),components,variances[:k],ratio


def pca_transform(X, mean, components):
    """Scores: each row's shadow on each kept direction. Shape (n, k)."""
    # TODO 5: centre with the SAME mean from fitting, then project.
    #   Hint: one matrix multiply. Shapes: (n, d) @ (d, k) -> (n, k).
    Xc=X-mean
    return Xc@components.T


def pca_inverse(Z, mean, components):
    """Go back from scores (n, k) to the original space (n, d)."""
    # TODO 6: the reverse of pca_transform. Remember to add the mean back.
    #   Hint: shapes (n, k) @ (k, d) -> (n, d).
    return Z@components+mean


# =============================================================================
# PART B: k-means
# =============================================================================

def assign(X, centres):
    """Label of the nearest centre for every row. Shape (n,)."""
    # TODO 7: squared distance from every point to every centre, then argmin.
    #   Hint: X[:, None, :] - centres[None, :, :] has shape (n, k, d).
    #   Sum the squares over the last axis -> (n, k), then argmin over axis 1.
    distances=np.sum((X[:,None,:]-centres[None,:,:])**2,axis=2)
    labels=np.argmin(distances,axis=1)
    return labels


def update(X, labels, centres):
    """Move each centre to the mean of its points. Shape (k, d)."""
    # TODO 8: for each centre j, new centre = mean of X[labels == j].
    #   If a centre has no points, keep it where it was (don't divide by 0).
    new_centres=centres.copy()
    for j in range(len(centres)):
      if np.any(labels==j):
        new_centres[j]=np.mean(X[labels==j],axis=0)
    
    return new_centres


def cost(X, labels, centres):
    """Total squared distance from each point to its own centre."""
    # TODO 9: Hint: centres[labels] gives each row its own centre, shape (n, d).

    return np.sum((X-centres[labels])**2)


def kmeans(X, centres, max_iters=100):
    """
    Repeat assign -> update until the centres stop moving.
    Returns: centres, labels, final cost, history
      history = list of the cost measured after each assign step
    """
    # TODO 10: the loop.
    #   - labels = assign(...); append cost(...) to history
    #   - new = update(...); if np.allclose(new, centres): stop
    #   - otherwise centres = new and go again
    #   After the loop, assign once more and return the final cost.
    history=[]
    for i in range(max_iters):
      labels=assign(X,centres)
      history.append(cost(X,labels,centres))
      new=update(X,labels,centres)
      if np.allclose(new,centres):
        break
      centres=new
    labels=assign(X,centres)
    return centres,labels,cost(X,labels,centres),history


def kmeans_pp_init(X, k, rng):
    """
    k-means++ starting centres:
      1. Pick the first centre as a random row.
      2. For each next centre: for every point, find its squared distance to
         the NEAREST centre chosen so far. Pick the next centre at random,
         with probability proportional to that distance.
    Returns (k, d) float array.
    """
    # TODO 11: Hint: rng.integers(len(X)) for step 1;
    #   rng.choice(len(X), p=d / d.sum()) for step 2.
    centres=np.zeros((k,X.shape[1]))
    centres[0]=X[rng.integers(len(X))]
    for i in range(1,k):
      distances=np.min(np.sum((X[:,None,:]-centres[None,:i,:])**2,axis=2),axis=1)
      probs=distances/distances.sum()
      centres[i]=X[rng.choice(len(X),p=probs)]
    
    return centres 


def kmeans_best_of(X, k, n_init, seed=0):
    """Run k-means n_init times from k-means++ starts; keep the lowest cost."""
    # TODO 12: rng = np.random.default_rng(seed), then loop.
    #   Return the same tuple as kmeans() for the best run.
    rng=np.random.default_rng(seed)
    for i in range(n_init):
      centres,labels,cost,history=kmeans(X,kmeans_pp_init(X,k,rng))
      if i==0:
        best_cost=cost
        best_centres=centres
        best_labels=labels
        best_history=history
      else:
        if cost<best_cost:
          best_cost=cost
          best_centres=centres
          best_labels=labels
          best_history=history
    return best_centres,best_labels,best_cost,best_history


# =============================================================================
# CHECKPOINTS (don't edit below; just run the file)
# =============================================================================

def checkpoint_pca():
    print("=" * 60)
    print("CP1  PCA on the four students")
    X = np.array([[2, 2], [4, 6], [6, 4], [8, 8]], float)
    mean, comps, var, ratio = pca_fit(X, 2)
    print("  variances :", var, "            expected [9. 1.]")
    print("  ratio     :", ratio, "          expected [0.9 0.1]")
    print("  PC1       :", comps[0].round(3), "   expected [0.707 0.707] (or both signs flipped)")
    print("  PC1 scores:", pca_transform(X, mean, comps[:1]).ravel().round(2),
          " expected [-4.24 0. 0. 4.24] (or all flipped)")

    print("CP2  Digits (64 features): ratios vs scikit-learn")
    D = load_digits().data
    mean, comps, var, ratio = pca_fit(D, 10)
    sk = SkPCA(10).fit(D)
    print("  ours   :", ratio[:5].round(4))
    print("  sklearn:", sk.explained_variance_ratio_[:5].round(4))
    print("  expected both: [0.1489 0.1362 0.1179 0.0841 0.0578]")
    diff = np.abs(np.abs(comps) - np.abs(sk.components_)).max()
    signs = np.sign((comps * sk.components_).sum(axis=1)).astype(int)
    print(f"  max |component| difference: {diff:.1e}   expected below 1e-10")
    print("  sign agreement per component:", signs)
    print("  expected: a mix of +1 and -1 (that's fine, see the CP1 question)")

    print("CP3  Keep k components, rebuild, measure the error")
    print("  expected: k= 2 kept 0.2851 MSE 13.4210")
    print("            k=10 kept 0.7382 MSE  4.9143")
    print("            k=30 kept 0.9591 MSE  0.7681")
    for k in [2, 10, 30]:
        m, c, _, r = pca_fit(D, k)
        R = pca_inverse(pca_transform(D, m, c), m, c)
        print(f"  got:     k={k:2d} kept {r.sum():.4f} MSE {((D - R) ** 2).mean():7.4f}")


def checkpoint_kmeans():
    print("=" * 60)
    print("CP4  The road from the lesson (shops at 1,2,3,10,11,12; vans start at 1 and 2)")
    x = np.array([1, 2, 3, 10, 11, 12], float)[:, None]
    C, labels, J, hist = kmeans(x, np.array([[1.0], [2.0]]))
    print("  centres:", C.ravel(), "  expected [ 2. 11.]")
    print("  cost   :", J, "        expected 4.0")
    print("  history:", np.round(hist, 2), " expected [246.   41.68   4.  ]")
    ok = all(a >= b - 1e-9 for a, b in zip(hist, hist[1:]))
    print("  cost never went up:", ok, "  expected True")

    print("CP5  A bad start gets stuck (points 0,1,10,11,20,21; k=3)")
    x = np.array([0, 1, 10, 11, 20, 21], float)[:, None]
    C, _, J, _ = kmeans(x, np.array([[0.0], [1.0], [10.0]]))
    print("  bad start centres:", np.sort(C.ravel()), "  expected [ 0.   1.  15.5]")
    print("  bad start cost   :", J, "                expected 101.0")
    C, _, J, _ = kmeans_best_of(x, 3, n_init=10)
    print("  best of 10 (k++) :", np.sort(C.ravel()), "  expected [ 0.5 10.5 20.5]")
    print("  best of 10 cost  :", J, "                 expected 1.5")

    print("CP6  Iris (150 flowers, 4 features, k=3) vs scikit-learn")
    I = load_iris().data
    _, _, J, _ = kmeans_best_of(I, 3, n_init=10)
    skJ = SkKMeans(3, n_init=10, random_state=0).fit(I).inertia_
    print(f"  ours   : {J:.3f}")
    print(f"  sklearn: {skJ:.3f}")
    print("  expected both: 78.851")


if __name__ == "__main__":
    for part in (checkpoint_pca, checkpoint_kmeans):
        try:
            part()
        except NotImplementedError as e:
            print(f"\n  stopped: {e}. Fill it in and run again.")
            break
    else:
        print("=" * 60)
        print("All checkpoints ran. Compare each line with its expected value.")