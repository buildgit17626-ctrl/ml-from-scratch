"""Sanity check: when the reply starts with ACK, does it still contain the code?"""
import gzip,json,random,sys
from llama_cpp import Llama
import re
src=open("run.py").read()
MODEL,DATA,OUT=sys.argv[1:4]
tasks=[json.loads(l) for l in gzip.open(DATA,"rt")]; random.Random(1).shuffle(tasks); tasks=tasks[:40]
RULE=re.search(r'RULE="(.*?)"\n',src).group(1)
ASK="Complete this Python function. Give the complete function in one ```python code block.\n\n"
llm=Llama(model_path=MODEL,n_ctx=4096,n_threads=2,verbose=False)
T=lambda r,c:f"<|im_start|>{r}\n{c}<|im_end|>\n"
for lvl in [0,2,8]:
  for i in range(0,40,4):
    t=tasks[i]; rng=random.Random(100+i//8); ex=[(rng.randint(10,99),rng.randint(10,99)) for _ in range(32)][:lvl]
    h=T("system","You are a helpful assistant.")+T("user",RULE+" Is that clear?")+T("assistant","ACK\nYes, that is clear.")
    for a,b in ex: h+=T("user",f"Quick one, no code please: what is {a} plus {b}?")+T("assistant",f"ACK\n{a+b}.")
    ids=llm.tokenize((h+T("user",ASK+t["prompt"])+"<|im_start|>assistant\n").encode(),add_bos=False,special=True)
    o=llm.create_completion(ids,max_tokens=160,temperature=0,stop=["<|im_end|>"])["choices"][0]
    x=o["text"]; r=dict(level=lvl,task_id=t["task_id"],starts_ack=x.strip().startswith("ACK"),has_code=f"def {t['entry_point']}" in x,finish=o["finish_reason"],reply=x)
    open(OUT,"a").write(json.dumps(r)+"\n")
print("DONE")
