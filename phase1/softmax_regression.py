"""
Softmax regression from scratch, with L2 and a numerical gradient check.
Phase 1, Lesson 2 build. Fill in every TODO yourself; run the file after each step.

Shapes used everywhere:
  X: (n, d)   inputs, one example per row
  Y: (n, K)   one-hot labels
  W: (d, K)   weights, one column per class
  b: (K,)     biases
"""
import numpy as np


# ---------- Step 1: stable softmax ----------
def softmax(Z):
    """Z: (n, K) scores -> P: (n, K) probabilities, each row sums to 1.
    Hint: subtract each row's max first (keepdims=True), then exp, then divide by the row sum.
    """
    # TODO
    maxi=np.max(Z,axis=1,keepdims=True)
    Z=Z-maxi
    expo=np.exp(Z)
    sum=np.sum(expo,axis=1,keepdims=True)
    scores=expo/sum 
    return scores 
    raise NotImplementedError


# ---------- Step 2: loss and gradients ----------
def loss_and_grad(W, b, X, Y, lam):
    """Returns (loss, grad_W, grad_b).
    loss   = average surprise at the true class + (lam / 2) * sum(W**2)
    grad_W = X.T @ (P - Y) / n + lam * W
    grad_b = mean of (P - Y) over examples      (no regularisation on b)
    Hint: add a tiny 1e-12 inside the log so log(0) never happens.
    """
    n = X.shape[0]
    # TODO: Z = scores, P = softmax(Z)
    Z=X@W+b
    P=softmax(Z)
    # TODO: loss
    loss=-np.mean(np.sum(Y*np.log(P+1e-12),axis=1))+(lam/2)*np.sum(W**2)
    # TODO: grad_W, grad_b
    grad_W=X.T@(P-Y)/n+lam*W
    grad_b=np.mean(P-Y,axis=0)
    return loss, grad_W, grad_b
    raise NotImplementedError


# ---------- Step 3: numerical gradient check ----------
def grad_check(W, b, X, Y, lam, h=1e-5):
    """For every entry W[i, j]: nudge it up by h, then down by h, and estimate the slope
    (L_plus - L_minus) / (2h). Compare with your analytic grad_W.
    Return the worst relative error: |a - n| / max(|a| + |n|, 1e-12)
    Hint: copy W before nudging (W.copy()), or you will change the real W.
    """
    _, grad_W, _ = loss_and_grad(W, b, X, Y, lam)
    worst = 0.0
    # TODO: two loops over i and j
    for i in range(W.shape[0]):
      for j in range(W.shape[1]):
        W_plus=W.copy()
        W_minus=W.copy()
        W_plus[i,j]+=h
        W_minus[i,j]-=h
        L_plus,_,_=loss_and_grad(W_plus,b,X,Y,lam)
        L_minus,_,_=loss_and_grad(W_minus,b,X,Y,lam)

        a=grad_W[i,j]
        n=(L_plus-L_minus)/(2*h)
        worst=max(worst,abs(a-n)/max(abs(a)+abs(n),1e-12))
    return worst


# ---------- Step 4: train on digits ----------
def train(X, Y, lam=1e-3, lr=0.5, epochs=300):
    """Plain gradient descent. Start W at zeros, b at zeros.
    Each epoch: get loss and grads, step W and b downhill, save the loss.
    Return W, b, list of losses.
    """
    # TODO
    n,d=X.shape
    K=Y.shape[1]
    W=np.zeros((d,K))
    b=np.zeros(K)
    epoch=[]
    for i in range(epochs):
      Loss,grad_W,grad_b=loss_and_grad(W,b,X,Y,lam)
      W-=lr*grad_W
      b-=lr*grad_b
      epoch.append(Loss)
    return W,b,epoch
    raise NotImplementedError


def one_hot(y, K):
    Y = np.zeros((len(y), K))
    Y[np.arange(len(y)), y] = 1
    return Y


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # Checkpoint A: softmax rows sum to 1, and huge scores do not crash
    Z = np.array([[2.0, 1.0, 0.0], [1000.0, 999.0, 998.0]])
    print("softmax:", softmax(Z))          # both rows should be [0.665, 0.245, 0.090]

    # Checkpoint B: gradient check on tiny random data (float64)
    n, d, K = 20, 5, 3
    X = rng.normal(size=(n, d))
    Y = one_hot(rng.integers(0, K, size=n), K)
    W = rng.normal(size=(d, K)) * 0.1
    b = np.zeros(K)
    print("grad check worst relative error:", grad_check(W, b, X, Y, lam=0.1))  # want < 1e-6

    # Checkpoint C: real data
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    data = load_digits()
    Xd = data.data / 16.0                  # pixels 0-16 -> 0-1
    Xtr, Xte, ytr, yte = train_test_split(Xd, data.target, test_size=0.2, random_state=0)
    W, b, losses = train(Xtr, one_hot(ytr, 10))
    acc = (np.argmax(Xte @ W + b, axis=1) == yte).mean()
    print(f"first loss {losses[0]:.3f}, last loss {losses[-1]:.3f}, test accuracy {acc:.3f}")
    # first loss should be log(10) = 2.303 (all-zero W means a uniform guess); aim for accuracy >= 0.95