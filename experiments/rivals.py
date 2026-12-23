"""Two forecasts of the closed loop that need no measurement: the clean majority of three notes and the copier of one random note. Exact chain (exact.c). Writes results/rivals.json. Usage: python rivals.py"""
import json, os
from single import line, CLEAN, COPY
Q = dict(q02=.02, q05=.05, q08=.08, q11=.11, q15=.15, q20=.2, q30=.3, q40=.4)
out = {n: {r: dict(zip(("60", "1000"), map(float, line([f], 1000, q=q, marks=(60, 1000))[0, :, 0]))) for r, q in Q.items()} for n, f in (("clean", CLEAN), ("copy", COPY))}
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/results/rivals.json", "w"))
for n, v in out.items(): print(n, {r: (round(x["60"], 3), round(x["1000"], 3)) for r, x in v.items()})
