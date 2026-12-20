# Stronger Huber baselines: cutoff at the 50th / 70th / 90th percentile of |r|
import numpy as np, persist_gb
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from run_experiment import data, corrupt
from sklearn.model_selection import train_test_split

def huber(X,y,Xte,yte,alpha,n_trees=200,lr=0.1,depth=3,seed=0):
    F=np.full(len(y),y.mean()); Ft=np.full(len(yte),y.mean())
    for t in range(n_trees):
        r=y-F; d=np.quantile(np.abs(r),alpha); g=np.clip(r,-d,d)
        tr=DecisionTreeRegressor(max_depth=depth,random_state=seed).fit(X,g)
        F+=lr*tr.predict(X); Ft+=lr*tr.predict(Xte)
    return np.sqrt(np.mean((yte-Ft)**2))

def one(name,kind,frac,seed):
    rng=np.random.default_rng(seed); X,y=data(name,seed)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=seed)
    Xtr,Xval,ytr,yval=train_test_split(Xtr,ytr,test_size=0.2,random_state=seed)
    ytr_n,mask=corrupt(ytr,frac,kind,rng)
    out={f"huber{int(a*100)}":huber(Xtr,ytr_n,Xte,yte,a,seed=seed) for a in [0.5,0.7,0.9]}
    out["persist_nb"]=persist_gb.boost(Xtr,ytr_n,Xte,yte,"persist_nb",seed=seed)["test_rmse"][-1]
    out["plain"]=persist_gb.boost(Xtr,ytr_n,Xte,yte,"plain",seed=seed)["test_rmse"][-1]
    return (name,kind,frac,out)

jobs=[(d,k,f,s) for d in ["friedman1","diabetes"] for k in ["outlier","swap"] for f in [0.0,0.2,0.3] for s in range(1,9)]
res=Parallel(n_jobs=2)(delayed(one)(*j) for j in jobs)
rng=np.random.default_rng(0)
for d in ["friedman1","diabetes"]:
  for k in ["outlier","swap"]:
    for f in [0.0,0.2,0.3]:
      rows=[o for (a,b,c,o) in res if a==d and b==k and c==f]
      best=min(["huber50","huber70","huber90"],key=lambda m:np.mean([o[m] for o in rows]))
      imp=np.array([100*(o[best]-o["persist_nb"])/o[best] for o in rows])
      bs=[rng.choice(imp,len(imp)).mean() for _ in range(5000)]
      means={m:round(np.mean([o[m] for o in rows]),3) for m in rows[0]}
      print(f"{d:9} {k:7} {int(f*100):>2}%  RMSE {means}  -> persist vs best Huber ({best}): {imp.mean():+.1f}% [{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}]")
