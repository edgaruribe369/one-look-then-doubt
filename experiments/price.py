"""Price and harm of every house rule for one false first note, three notes read, clean majority: looks and wrong conclusions in 1,000 sessions. Exact law (exact.c), no simulation. Also the least number of looks (theorem 1) and the shares of single topics for the figure.
Writes results/price.json. Usage: python price.py"""
import json, os
import numpy as np
from single import line, CLEAN, ORDER
HERE = os.path.dirname(os.path.abspath(__file__))
H = lambda n: float(np.sum(1. / np.arange(1, n + 1)))
least = lambda k, T: k * (1 + H(T) - H(k))
Q = [.002, .005, .01, .015, .02, .03, .04, .05, .06, .08, .1, 1 / 9, .13, .15, .175, .2, .225, .25, .275, .3, .325, .35, .4, .45, .5]
out = dict(random=[[q, *line([CLEAN], 1000, q=q)[0, 1].tolist()] for q in Q], least={f"{k}|{T}": least(k, T) for k in (1, 2, 3, 5, 9) for T in (20, 50, 100, 1000, 10 ** 6)})      # q, wrong majority, looks, wrong conclusions
S = json.load(open(HERE + "/results/single.json")); out["single"] = {}
for n in ORDER: v = np.array(S[n]["need"]); out["single"][n] = [float((v < 1e-9).mean()), float(((v >= 1e-9) & (v <= 1 / 9 + 1e-6)).mean()), float(((v > 1 / 9 + 1e-6) & (v <= .2 + 1e-6)).mean()), float((v > .2 + 1e-6).mean())]
json.dump(out, open(HERE + "/results/price.json", "w"))
print({k: round(v, 2) for k, v in out["least"].items()}); print({n: np.round(v, 3).tolist() for n, v in out["single"].items()}); print([[round(x, 3) for x in r] for r in out["random"]][::4])
