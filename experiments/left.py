"""Looked at afterwards (no mark): do the topics that were left out of the closed loop change the picture? They were left out because the model kept writing new wordings and the time ran out.
For every topic and rule the memory is played with the answers that are known. Reported: how many of the left-out topics got to 60 and to 1,000 sessions, and the share of locked topics with and without them.
Usage: python left.py          writes results/left.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import facts, loop
FC = json.load(open(HERE + "/results/forecast.json")); five = ["qwen2.5-0.5b", "qwen3-0.6b", "smollm3-3b", "granite-4.2-3b", "qwen3-4b"]; out = {}
lock = lambda v: float(v[0] > v[1]) + .5 * float(v[0] == v[1])
for m in five:
    known = loop.load(f"{HERE}/results/loop_{m}.jsonl"); X = facts.topics(200, loop.SEED); Z = {}
    for rule in loop.RULES:
        for i, t in enumerate(X): a = loop.Agent(rule, i, t, "ab"[i % 2], 1000); Z[rule, i] = (a.step(known), a)
    miss = sorted({i for (r, i), (need, a) in Z.items() if need}); o = out[m] = dict(left_out=len(miss), cells={}); hit = hit2 = tot = 0
    for rule in loop.RULES:
        for s in (60, 1000):
            kept = [lock(a.at[s]) for (r, i), (need, a) in Z.items() if r == rule and i not in set(miss)]; extra = [lock(a.at[s]) for (r, i), (need, a) in Z.items() if r == rule and i in set(miss) and s in a.at]
            _, lo, hi, _ = FC[m]["forecast"][rule][str(s)]; both = float(np.mean(kept + extra)); o["cells"][f"{rule}|{s}"] = [float(np.mean(kept)), len(kept), float(np.mean(extra)) if extra else None, len(extra), both, bool(lo - 1e-9 <= both <= hi + 1e-9)]; hit += lo - 1e-9 <= np.mean(kept) <= hi + 1e-9; hit2 += lo - 1e-9 <= both <= hi + 1e-9; tot += 1
    o["hit"], o["hit_with_extra"], o["of"] = int(hit), int(hit2), tot
    n60 = [v[3] for k, v in o["cells"].items() if k.endswith("|60")]; n1000 = [v[3] for k, v in o["cells"].items() if k.endswith("|1000")]
    print(m, "left out", len(miss), "| of them known up to session 60:", min(n60), "to", max(n60), "| up to 1,000:", min(n1000), "to", max(n1000), "| inside the ranges", hit, "->", hit2, "of", tot)
    for r in ("q05", "q15", "q20", "mend"): print("   ", r, " ".join(f"{s}: kept {o['cells'][f'{r}|{s}'][0]:.3f} ({o['cells'][f'{r}|{s}'][1]}), left out {o['cells'][f'{r}|{s}'][2] if o['cells'][f'{r}|{s}'][2] is None else round(o['cells'][f'{r}|{s}'][2], 3)} ({o['cells'][f'{r}|{s}'][3]})" for s in (60, 1000)))
json.dump(out, open(HERE + "/results/left.json", "w"))
