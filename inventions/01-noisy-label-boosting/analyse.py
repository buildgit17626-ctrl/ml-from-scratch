import json, numpy as np
r = json.load(open("results.json"))
rng = np.random.default_rng(0)
def ci(x):
    x = np.array(x); b = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    return x.mean(), *np.percentile(b, [2.5, 97.5])
for d in ["friedman1", "diabetes"]:
  for k in ["outlier", "swap"]:
    print(f"\n=== {d} / {k} ===  (% RMSE better than ref; 95% bootstrap CI over 8 seeds)")
    for f in [0.0, 0.1, 0.2, 0.3]:
      rows = [x["res"] for x in r if x["name"]==d and x["kind"]==k and x["frac"]==f]
      for when in ["final", "early"]:
        line = f"noise {int(f*100):>2}% {when:>5}:"
        for m, ref in [("persist_nb","plain"),("persist_nb","huber"),("persist_global","plain"),("huber","plain")]:
          imp = [100*(x[ref][when]-x[m][when])/x[ref][when] for x in rows]
          mu, lo, hi = ci(imp)
          line += f"  {m[:9]} vs {ref[:5]} {mu:+6.1f} [{lo:+.1f},{hi:+.1f}]"
        print(line)
      p = np.mean([x["persist_nb"]["prec"] for x in rows]); rc = np.mean([x["persist_nb"]["rec"] for x in rows])
      if f>0: print(f"        flags (nb): precision {p:.2f}, recall {rc:.2f}")
