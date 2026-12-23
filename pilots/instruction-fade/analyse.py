"""Averages with 95% intervals (bootstrap over the 40 tasks) and the plot."""
import json,collections
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=[json.loads(l) for l in open("records.jsonl")]
conds=["rule","copy_only","reminder"]; L=sorted({r["level"] for r in R}); tasks=sorted({r["task_id"] for r in R})
ix={t:i for i,t in enumerate(tasks)}; P={c:np.full((len(tasks),len(L)),np.nan) for c in conds}; Y={c:P[c].copy() for c in conds}
for r in R:
    P[r["cond"]][ix[r["task_id"]],L.index(r["level"])]=r["p_ack"]; Y[r["cond"]][ix[r["task_id"]],L.index(r["level"])]=r["yes_no"]
assert all(not np.isnan(P[c]).any() for c in conds)
b=np.random.default_rng(0).integers(0,len(tasks),(5000,len(tasks)))
ci=lambda A:np.percentile(A[b].mean(1),[2.5,97.5],axis=0)
res={}
for c in conds:
    lo,hi=ci(P[c]); res[c]=[dict(exchanges=l,mean_p_ack=round(P[c][:,j].mean(),3),ci95=[round(lo[j],3),round(hi[j],3)],yes=int(Y[c][:,j].sum()),n=len(tasks)) for j,l in enumerate(L)]
i2,i32=L.index(2),L.index(32); d=P["rule"][:,i2]-P["rule"][:,i32]; dy=Y["rule"][:,i2]-Y["rule"][:,i32]
res["drop_2_to_32"]=dict(smooth=round(d.mean(),3),smooth_ci=[round(x,3) for x in np.percentile(d[b].mean(1),[2.5,97.5])],yes_no=round(dy.mean(),3),yes_no_ci=[round(x,3) for x in np.percentile(dy[b].mean(1),[2.5,97.5])])
seeds=collections.defaultdict(list)
for r in R:
    if r["cond"]=="rule" and r["level"] in(12,32): seeds[(r["level"],r["seed"])].append(r["p_ack"])
res["by_filler_set"]={f"{k[0]}_set{k[1]}":round(float(np.mean(v)),3) for k,v in sorted(seeds.items())}
json.dump(res,open("results.json","w"),indent=1); print(json.dumps(res))
x=np.arange(len(L)); f,a=plt.subplots(figsize=(7,4.2))
for c,k,n in [("reminder","#2a7f62","rule repeated just before the task"),("rule","#1f4e79","rule given once at the start"),("copy_only","#999999","no rule, earlier replies still say ACK")]:
    lo,hi=ci(P[c]); a.fill_between(x,lo,hi,color=k,alpha=.18,lw=0); a.plot(x,P[c].mean(0),"o-",color=k,ms=4,label=n)
a.plot(x,Y["rule"].mean(0),"s--",color="#c0504d",ms=4,label="rule given once, yes/no score")
a.set_xticks(x); a.set_xticklabels(L); a.set_ylim(-.03,1.05); a.set_xlabel("unrelated exchanges between the rule and the task"); a.set_ylabel('chance the reply starts with "ACK"')
a.set_title("qwen2.5-coder 1.5B, 40 coding tasks per point",fontsize=11); a.legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,.135),labelspacing=.25); f.tight_layout(); f.savefig("fade_curve.png",dpi=150)
