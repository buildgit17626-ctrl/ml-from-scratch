"""Step 1: generate HumanEval solutions with qwen2.5-coder 0.5B, test them,
and save the model's final-layer hidden state (mean over tokens) for each attempt."""
import gzip, json, os, re, subprocess, sys, tempfile, time
import numpy as np
from llama_cpp import Llama, LLAMA_POOLING_TYPE_MEAN

MODEL = sys.argv[1]
DATA = sys.argv[2]
OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)

tasks = [json.loads(l) for l in gzip.open(DATA, "rt")]
gen = Llama(model_path=MODEL, n_ctx=2048, n_threads=4, seed=0, verbose=False)
emb = Llama(model_path=MODEL, n_ctx=2048, n_threads=4, embedding=True,
            pooling_type=LLAMA_POOLING_TYPE_MEAN, verbose=False)

def extract(text, prompt, entry):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if f"def {entry}" not in code:
        code = prompt + code
    return code

def run_test(code, task):
    prog = code + "\n\n" + task["test"] + f"\n\ncheck({task['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(prog); path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return "pass", ""
        err = r.stderr.strip().splitlines()
        last = err[-1] if err else ""
        kind = last.split(":")[0].strip() or "UnknownError"
        return kind, last[:200]
    except subprocess.TimeoutExpired:
        return "Timeout", ""
    finally:
        os.unlink(path)

done = set()
rec_path = os.path.join(OUT, "records.jsonl")
if os.path.exists(rec_path):
    done = {json.loads(l)["task_id"] for l in open(rec_path)}
vecs_path = os.path.join(OUT, "hidden")
os.makedirs(vecs_path, exist_ok=True)

for t in tasks:
    if t["task_id"] in done:
        continue
    t0 = time.time()
    msg = ("Complete this Python function. Reply with only the complete function "
           "in one ```python code block.\n\n" + t["prompt"])
    out = gen.create_chat_completion(messages=[{"role": "user", "content": msg}],
                                     temperature=0.0, max_tokens=384)
    text = out["choices"][0]["message"]["content"]
    code = extract(text, t["prompt"], t["entry_point"])
    status, detail = run_test(code, t)
    vec = np.array(emb.embed(t["prompt"] + "\n" + code), dtype=np.float32)
    np.save(os.path.join(vecs_path, t["task_id"].replace("/", "_") + ".npy"), vec)
    rec = {"task_id": t["task_id"], "status": status, "detail": detail,
           "code_chars": len(code), "seconds": round(time.time() - t0, 1), "code": code}
    with open(rec_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(t["task_id"], status, rec["seconds"], flush=True)
print("DONE", flush=True)
