"""How much does "one look, then a look at every disagreement" lose if the reader is careless? Exact law (exact.c), three different notes, one false first note. Looked at afterward, no mark depends on it.
1. slips: notes that agree are repeated, but with probability e the other answer is written. 2. the six models if they answer by chance (temperature 1) instead of with the likelier word.
Writes results/robust.json. Usage: python robust.py"""
import json, os
import numpy as np
from single import line, ORDER
from forecast import chances
HERE = os.path.dirname(os.path.abspath(__file__)); T = (100, 1000, 2000); out = {"slips": {}, "chance": {}}
slip = lambda e: [e, 1 - e, e, .5, 1 - e, e, .5, .5, 1 - e]


def root(k, e):
    a, b = 0., .5
    for _ in range(80):
        m = (a + b) / 2; a, b = (m, b) if e * (1 - m) ** k + (1 - e) * m ** k > m else (a, m)
    return a


for e in (0., .001, .01, .05, .1):
    r = {f"first{f}": line([slip(e)], 2000, first=f, doubt=1., marks=T)[0] for f in (1, 0)}; x = root(3, e)
    out["slips"][str(e)] = dict(share=x, looks=1 - x ** 3 - (1 - x) ** 3, late=float(r["first1"][2, 1] - r["first1"][1, 1]) / 1000, late_wrong=float(r["first1"][2, 2] - r["first1"][1, 2]) / 1000, **{n: v.tolist() for n, v in r.items()})
    print(e, "limit of the share", round(x, 5), "looks per session", round(out["slips"][str(e)]["looks"], 5), "measured between 1,000 and 2,000:", round(out["slips"][str(e)]["late"], 5), "first look:", r["first1"][1].round(3), "without:", r["first0"][1].round(3))
for n in ORDER:
    S = {}
    for i, t, p, w in chances(json.load(open(f"{HERE}/results/curves_{n}.json"))):
        if len(p) <= 3: S.setdefault((i, t), {}).setdefault((len(p), p.count("1")), []).append(w)
    F = [[float(np.mean(S[x][k, j])) for k in (1, 2, 3) for j in range(k + 1)] for x in sorted(S)]; d = line(F, 1000, first=1, doubt=1.); s = [max(f[5], 1 - f[8]) for f in F]
    out["chance"][n] = dict(slip=float(np.mean([(f[5] + 1 - f[8]) / 2 for f in F])), worst_slip=float(max(s)), looks=d[:, 1, 1].mean().item(), locked=d[:, 1, 0].mean().item(), worst=d[:, 1, 0].max().item(), wrong=d[:, 1, 2].mean().item(), locked100=d[:, 0, 0].mean().item(), random20=line(F, 1000, q=.2).mean(0)[1].tolist())
    print(n, {k: np.round(v, 4).tolist() for k, v in out["chance"][n].items()})
json.dump(out, open(HERE + "/results/robust.json", "w"))
