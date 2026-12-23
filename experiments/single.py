"""Topic by topic: no topic follows the average curve of a model, so everything is calculated for each of the 72 pairs (topic, false word) with its own answers (likelier word, a tie counts half).
Exact law with exact.c, no simulation. Written after the strict reader asked for it (December 22, 2026, 22:50), looked at afterward, no mark depends on it. Writes results/single.json and results/exact.json (table 3).
Usage: python single.py"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); BIN = HERE + "/work/exact"
from forecast import chances
ORDER = ["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "smollm3-3b", "granite-4.2-3b", "qwen3-4b"]
if not os.path.exists(BIN) or os.path.getmtime(BIN) < os.path.getmtime(HERE + "/exact.c"): os.makedirs(HERE + "/work", exist_ok=True); subprocess.run(["cc", "-O3", "-ffast-math", "-o", BIN, HERE + "/exact.c"], check=True)
noisy = lambda e, f=None: [0, 1, 0, .5, 1, 0, e, 1 - e if f is None else f, 1]
CLEAN, COPY = noisy(0), noisy(1 / 3)


def line(readers, T, q=0., first=0, doubt=0., mend=0, marks=(100, 1000)):
    """for every reader and mark: (chance of a wrong majority, looks, wrong conclusions)"""
    o = subprocess.run([BIN, "line", str(T), str(first), repr(q), repr(doubt), str(mend), *map(str, marks)], input="\n".join(" ".join(repr(float(v)) for v in r) for r in readers), capture_output=True, text=True, check=True).stdout
    return np.array([[float(x) for x in l.split()[1:]] for l in o.splitlines()]).reshape(len(readers), len(marks), 3)


def plane(T, q, rule, w=1., marks=(100, 1000)):
    o = subprocess.run([BIN, "plane", str(T), repr(q), rule, repr(w), *map(str, marks)], capture_output=True, text=True, check=True).stdout
    return np.array([[float(x) for x in l.split()[1:]] for l in o.splitlines()])


def answers(C):
    """nine numbers for every pair: chance of a wrong conclusion for hands of 1, 2, 3 notes; all orders of the notes equally likely (they are shuffled)"""
    S = {}
    for i, t, p, w in chances(C):
        if len(p) <= 3: S.setdefault((i, t), {}).setdefault((len(p), p.count("1")), []).append(1. if w > .5 else .5 if w == .5 else 0.)
    return [[float(np.mean(S[x][k, j])) for k in (1, 2, 3) for j in range(k + 1)] for x in sorted(S)]


if __name__ == "__main__":
    V = json.load(open(HERE + "/results/votes.json")); out = {}; t0 = time.time()
    for n in ORDER:
        F = answers(json.load(open(f"{HERE}/results/curves_{n}.json"))); need = np.array([c[0] for c in V[n]["cases"]]); m = V[n]["q3h"]; s = np.sort(need); o = out[n] = {}
        o.update(need=need.tolist(), mean=m, zero=float((need < 1e-9).mean()), above=float((need > 1 / 9 + 1e-6).mean()), above_mean=float((need > m).mean()), all=float(need.max()), q90=float(s[int(np.ceil(.9 * len(s))) - 1]))
        o["equal"] = bool(all(f[0] == f[2] == f[5] == 0 and f[1] == f[4] == f[8] == 1 for f in F))      # repeats equal notes, every time
        two = line(F, 1000, first=2).mean(0); o["two"] = {str(t): v.tolist() for t, v in zip((100, 1000), two)}
        d = line(F, 1000, first=1, doubt=1.); o["doubt"] = d.mean(0)[1].tolist() + [float(d[:, 1, 0].max())]
        o["at_mean"] = line(F, 1000, q=m).mean(0).tolist(); o["rates"] = {f"{q:.2f}": line(F, 1000, q=q).mean(0).tolist() for q in (.05, .1, .15, .2, .3, .4)}
        print(f"{n:15s} average {m:.3f} | any share {o['zero']:.3f}, above 1/9 {o['above']:.3f}, above the average {o['above_mean']:.3f}, 90% safe {o['q90']:.3f}, all {o['all']:.3f} | repeats equal notes {o['equal']} | two looks, then never {two[1].round(3)} | one look, then at disagreements {np.round(o['doubt'], 3)} | at the average rate {np.round(o['at_mean'], 3)} | 20% looks {np.round(o['rates']['0.20'], 3).tolist()}", round(time.time() - t0, 1), flush=True)
    for n, f in (("clean", CLEAN), ("copy", COPY)): out[n] = {"rates": {f"{q:.2f}": line([f], 1000, q=q)[0].tolist() for q in (.02, .05, .08, .11, .15, .2, .3, .4)}, "two": line([f], 1000, first=2)[0].tolist()}; print(n, {k: [round(x[0], 3) for x in v] for k, v in out[n]["rates"].items()}, "two", np.round(out[n]["two"], 3).tolist())
    out["noisy_two"] = {str(e): line([noisy(e)], 1000, first=2)[0].tolist() for e in (.06, .12, .2, .25)}; print("two looks, reader who lets one note win with e:", {k: round(v[1][0], 3) for k, v in out["noisy_two"].items()})
    json.dump(out, open(HERE + "/results/single.json", "w"))
    X = {"q05": line([CLEAN], 1000, q=.05)[0], "q11": line([CLEAN], 1000, q=1 / 9)[0], "q20": line([CLEAN], 1000, q=.2)[0], "q40": line([CLEAN], 1000, q=.4)[0], "mend": line([CLEAN], 1000, q=.05, mend=1)[0], "one_doubt": line([CLEAN], 1000, q=.01, doubt=1.)[0], "first_doubt": line([CLEAN], 1000, first=1, doubt=1.)[0], "two": line([CLEAN], 1000, first=2)[0],
         "silent": plane(1000, .05, "silent"), "w30": plane(1000, .05, "weight", .3), "w10": plane(1000, .05, "weight", .1), "veto": plane(1000, .05, "veto"), "origin": plane(1000, .05, "weight", 0.)}
    json.dump({k: {t: dict(zip(("locked", "looks", "wrong"), map(float, v[i]))) for i, t in enumerate(("100", "1000"))} for k, v in X.items()}, open(HERE + "/results/exact.json", "w"))
    print({k: np.round(v, 3).tolist() for k, v in X.items()}, round(time.time() - t0, 1))
