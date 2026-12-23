"""A checked note overrules concluded ones, simulated with veto.c. Writes results/veto.json. Usage: python veto.py"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); BIN = HERE + "/work/veto"
def run(N, T, k, q, marks, seed=1):
    if not os.path.exists(BIN): os.makedirs(HERE + "/work", exist_ok=True); subprocess.run(["cc", "-O3", "-o", BIN, HERE + "/veto.c"], check=True)
    o = subprocess.run([BIN, str(N), str(T), str(k), str(q), str(seed), *map(str, marks)], capture_output=True, text=True, check=True).stdout
    return {l.split()[0]: dict(zip(("locked", "looks", "wrong"), map(float, l.split()[1:]))) for l in o.splitlines()}
if __name__ == "__main__":
    out = {f"{k}_{q}": run(10000, 1000, k, q, (100, 1000)) for k, q in ((3, .05), (9, .05), (3, .1), (9, .1))}; out["long"] = {f"{k}_{q}": run(300, 30000, k, q, (1000, 10000, 30000)) for k, q in ((3, .03), (3, .06), (9, .02), (9, .042))}
    json.dump(out, open(HERE + "/results/veto.json", "w")); print(json.dumps(out, indent=0))
