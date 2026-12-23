"""Step 2: (a) can a simple linear probe tell pass from fail using the hidden state?
(b) do failures form groups in hidden-state space, and do those groups match error types?"""
import json, os, sys
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

OUT = sys.argv[1]
recs = [json.loads(l) for l in open(os.path.join(OUT, "records.jsonl"))]
X = np.stack([np.load(os.path.join(OUT, "hidden", r["task_id"].replace("/", "_") + ".npy")) for r in recs])
y = np.array([r["status"] != "pass" for r in recs], dtype=int)   # 1 = fail
L = np.log(np.array([[r["code_chars"]] for r in recs], dtype=float))

res = {"n_tasks": len(recs), "n_pass": int((y == 0).sum()), "n_fail": int(y.sum()),
       "failure_types": dict(Counter(r["status"] for r in recs if r["status"] != "pass"))}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
probe = make_pipeline(StandardScaler(), PCA(n_components=20, random_state=0),
                      LogisticRegression(max_iter=2000, C=0.1))
auc_h = cross_val_score(probe, X, y, cv=cv, scoring="roc_auc")
auc_l = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), L, y, cv=cv, scoring="roc_auc")
res["probe_auc_hidden"] = [round(float(auc_h.mean()), 3), round(float(auc_h.std()), 3)]
res["probe_auc_length_baseline"] = [round(float(auc_l.mean()), 3), round(float(auc_l.std()), 3)]

fail_idx = np.where(y == 1)[0]
Xf = StandardScaler().fit_transform(X[fail_idx])
Zf = PCA(n_components=min(10, len(fail_idx) - 1), random_state=0).fit_transform(Xf)
best = None
for k in range(2, 6):
    lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Zf)
    s = silhouette_score(Zf, lab)
    res.setdefault("silhouette_by_k", {})[k] = round(float(s), 3)
    if best is None or s > best[0]:
        best = (s, k, lab)
s, k, lab = best
types = [recs[i]["status"] for i in fail_idx]
res["chosen_k"] = k
res["ari_clusters_vs_error_type"] = round(float(adjusted_rand_score(types, lab)), 3)
clusters = []
for c in range(k):
    members = [fail_idx[j] for j in range(len(fail_idx)) if lab[j] == c]
    clusters.append({"cluster": c, "size": len(members),
                     "error_types": dict(Counter(recs[i]["status"] for i in members)),
                     "median_code_chars": int(np.median([recs[i]["code_chars"] for i in members])),
                     "tasks": [recs[i]["task_id"] for i in members]})
res["clusters"] = clusters
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
print(json.dumps({k2: v for k2, v in res.items() if k2 != "clusters"}, indent=2))
for c in clusters:
    print(c["cluster"], c["size"], c["error_types"], c["median_code_chars"], c["tasks"][:8])
