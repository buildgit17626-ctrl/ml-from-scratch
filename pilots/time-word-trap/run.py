"""Follow-up to MemoryGraph's wrong answers. The model answered some questions with a
timestamp from the memory note. Is the word "time" in the question the trigger?
Same 20 prompts, with only the topic name swapped (or the timestamps removed)."""
import json,re,sys,collections
from llama_cpp import Llama
P=[json.loads(l) for l in open("prompts.jsonl")]
llm=Llama(model_path=sys.argv[1],n_ctx=2048,n_threads=2,seed=20261203,verbose=False)
TS=re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+\+00:00"); ISTIME=re.compile(r"\d{4}-\d\d-\d\d|\d\d:\d\d")
def ask(p):
    ids=llm.tokenize(p.encode(),add_bos=False,special=True)
    return llm.create_completion(ids,max_tokens=40,temperature=0,stop=["<|im_end|>"])["choices"][0]["text"].strip()
conds={"original":lambda r:r["prompt"]}
for name in["meeting time","meeting style","meeting place","drink time","drink style","exercise time","exercise style"]:
    conds[name]=lambda r,n=name:r["prompt"].replace(r["slot"],n)
conds["meeting time, no timestamps"]=lambda r:TS.sub("unknown",r["prompt"].replace(r["slot"],"meeting time"))
out=open("records.jsonl","w"); S={}
for c,f in conds.items():
    k=collections.Counter()
    for r in P:
        p=f(r); a=ask(p); kind="timestamp" if ISTIME.search(a) else "correct" if r["gold"].lower() in a.lower() else "other wrong"
        k[kind]+=1; out.write(json.dumps(dict(condition=c,id=r["id"],slot=r["slot"],gold=r["gold"],answer=a,kind=kind))+"\n")
        if c=="original" and a!=r["original_answer"].strip(): print("differs from original run:",r["id"],repr(a),repr(r["original_answer"]))
    S[c]=dict(k); print(c,dict(k),flush=True)
json.dump(S,open("results.json","w"),indent=1)
