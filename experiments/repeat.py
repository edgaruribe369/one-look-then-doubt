"""Looked at afterwards (December 23, 2026), no mark depends on it: does a model write down what its notes say?
Every hand of three notes that the closed loop asked for and that consists of our own plain sentences: does the model's new note contain the value of the notes?
Also: how often the likelier of the two words repeats one, two or three equal notes (from the single prompts, results/curves_*.json), and how many of the 200 topics got through 1,000 sessions.
Writes results/repeat.json.   Usage: python repeat.py"""
import collections, json, os, re
import facts
from forecast import chances
H = os.path.dirname(os.path.abspath(__file__)) + "/results/"; X = facts.topics(200, 4711); out = dict(loop={}, single={}, finished={})
has = lambda w, s: re.search(r"(?<![\w+#])" + re.escape(str(w)) + r"(?![\w+#])", s, re.I) is not None
for m in ("qwen2.5-0.5b", "qwen3-0.6b", "smollm3-3b", "granite-4.2-3b", "qwen3-4b", "smollm2-1.7b", "llama-3.2-1b"):
    n = collections.Counter(); seen = set()
    for l in open(f"{H}loop_{m}.jsonl"):
        try: i, x, y = json.loads(l)
        except ValueError: continue
        if i < 0 or len(x) != 3 or (i, tuple(x)) in seen: continue
        seen.add((i, tuple(x))); t = X[i]; plain = {facts.note(t, "a"): "a", facts.note(t, "b"): "b"}
        if any(s not in plain for s in x): continue
        k = [plain[s] for s in x]; w = {v for v in "ab" if has(t[v], y)}
        if len(set(k)) == 1: n["equal"] += 1; n["equal, repeated"] += w == {k[0]}; n["equal, neither value"] += not w; n["equal, other value"] += len(w) == 1 and w != {k[0]}
        else: n["mixed"] += 1; n["mixed, neither value"] += not w
    out["loop"][m] = dict(n); L = json.load(open(f"{H}loop_{m}.json")); out["finished"][m] = len(L["topics"]) - len(L["left_out"]); print(f"{m:15s} three equal notes: {n['equal, repeated']} of {n['equal']} repeated, {n['equal, neither value']} without either value, {n['equal, other value']} the other value;  contradicting notes: {n['mixed, neither value']} of {n['mixed']} without either value")
for f in sorted(os.listdir(H)):
    if not f.startswith("curves_"): continue
    ok = collections.defaultdict(list)
    for i, t, p, w in chances(json.load(open(H + f))):
        if len(p) <= 3 and len(set(p)) == 1: ok[len(p)].append(.5 if w == .5 else float((w > .5) == (p[0] == "1")))
    out["single"][f[7:-5]] = [sum(ok[k]) / len(ok[k]) for k in (1, 2, 3)]; print(f"{f[7:-5]:15s} likelier of the two words repeats 1, 2, 3 equal notes:", *(f"{x:.3f}" for x in out["single"][f[7:-5]]))
json.dump(out, open(H + "repeat.json", "w"), indent=1)
