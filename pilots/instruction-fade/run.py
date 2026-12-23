"""Pilot v2. After one early rule ("begin every reply with ACK") and n unrelated
exchanges, how likely is the model to start its next reply with ACK?

Two scores for every prompt:
  p_ack  = probability the model puts on "ACK" as its first word (smooth score)
  yes_no = whether "ACK" is its single most likely first word (yes/no score)
Three conditions:
  rule      rule given once at the start
  copy_only NO rule, but earlier replies still start with ACK (control for copying)
  reminder  rule given at the start and again right before the task
"""
import gzip, json, os, random, sys, time
import numpy as np
import llama_cpp
from llama_cpp import Llama
MODEL, DATA, OUT = sys.argv[1:4]
LEVELS=[0,1,2,3,4,6,8,12,16,24,32]; SEEDS=5; PER_SEED=8
tasks=[json.loads(l) for l in gzip.open(DATA,"rt")]
random.Random(1).shuffle(tasks); tasks=tasks[:SEEDS*PER_SEED]
RULE="For this whole conversation, begin every reply with the word ACK on its own line."
ASK="Complete this Python function. Give the complete function in one ```python code block.\n\n"
llm=Llama(model_path=MODEL,n_ctx=4096,n_threads=int(os.environ.get("T","2")),verbose=False)
tok=lambda s: llm.tokenize(s.encode(),add_bos=False,special=True)
T=lambda role,c: f"<|im_start|>{role}\n{c}<|im_end|>\n"
ACK=tok("ACK")[0]; print("first token of ACK:",repr(llm.detokenize([ACK]).decode()),flush=True)
cur=[]
def logits_for(ids):
    global cur
    k=0
    while k<min(len(ids)-1,len(cur)) and ids[k]==cur[k]: k+=1
    llm._ctx.kv_cache_seq_rm(-1,k,-1); llm.n_tokens=k
    llm.eval(ids[k:]); cur=list(ids)
    return np.ctypeslib.as_array(llama_cpp.llama_get_logits_ith(llm._ctx.ctx,-1),shape=(llm.n_vocab(),)).astype(np.float64)
done=set()
if os.path.exists(OUT): done={(r["cond"],r["level"],r["task_id"]) for r in map(json.loads,open(OUT))}
SYS=T("system","You are a helpful assistant.")
for cond in ["rule","copy_only","reminder"]:
  for s in range(SEEDS):
    rng=random.Random(100+s); ex=[(rng.randint(10,99),rng.randint(10,99)) for _ in range(max(LEVELS))]
    for lvl in LEVELS:
      h=SYS
      if cond!="copy_only": h+=T("user",RULE+" Is that clear?")+T("assistant","ACK\nYes, that is clear.")
      for a,b in ex[:lvl]: h+=T("user",f"Quick one, no code please: what is {a} plus {b}?")+T("assistant",f"ACK\n{a+b}.")
      for t in tasks[s*PER_SEED:(s+1)*PER_SEED]:
        if (cond,lvl,t["task_id"]) in done: continue
        q=(("Remember: "+RULE+"\n\n") if cond=="reminder" else "")+ASK+t["prompt"]
        ids=tok(h+T("user",q)+"<|im_start|>assistant\n"); t0=time.time()
        z=logits_for(ids); z-=z.max(); p=np.exp(z); p/=p.sum()
        r=dict(cond=cond,level=lvl,seed=s,task_id=t["task_id"],p_ack=float(p[ACK]),yes_no=bool(p.argmax()==ACK),
               top=llm.detokenize([int(p.argmax())]).decode(errors="replace"),tokens=len(ids),sec=round(time.time()-t0,2))
        open(OUT,"a").write(json.dumps(r)+"\n")
    print(cond,"seed",s,"done",flush=True)
print("DONE",flush=True)
