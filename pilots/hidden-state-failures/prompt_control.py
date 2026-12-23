"""Control: embed the task prompt only (no generated code). If this probe does as well,
the hidden-state signal is about task difficulty, not about the model's own solution."""
import gzip, json, os, sys
import numpy as np
from llama_cpp import Llama, LLAMA_POOLING_TYPE_MEAN
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
MODEL, DATA, OUT = sys.argv[1:4]
tasks = {json.loads(l)["task_id"]: json.loads(l) for l in gzip.open(DATA, "rt")}
recs = [json.loads(l) for l in open(os.path.join(OUT, "records.jsonl"))]
emb = Llama(model_path=MODEL, n_ctx=2048, n_threads=4, embedding=True, pooling_type=LLAMA_POOLING_TYPE_MEAN, verbose=False)
P = np.stack([np.array(emb.embed(tasks[r["task_id"]]["prompt"]), dtype=np.float32) for r in recs])
y = np.array([r["status"] != "pass" for r in recs], dtype=int)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
probe = make_pipeline(StandardScaler(), PCA(n_components=20, random_state=0), LogisticRegression(max_iter=2000, C=0.1))
a = cross_val_score(probe, P, y, cv=cv, scoring="roc_auc")
res = json.load(open(os.path.join(OUT, "results.json")))
res["probe_auc_prompt_only_control"] = [round(float(a.mean()), 3), round(float(a.std()), 3)]
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
print(res["probe_auc_prompt_only_control"])
