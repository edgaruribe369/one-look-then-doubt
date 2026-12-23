"""Grades the ten marks of marks.md from the result files. Written on December 22, 2026, before the closed loop had started; the definitions are those of the sealed programs forecast.py and loop.py.
Usage: python grade.py            writes results/marks.json"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); R = HERE + "/results/"
import forecast
six = ["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "granite-4.2-3b", "smollm3-3b", "qwen3-4b"]; five = six[1:]
F, V = json.load(open(R + "forecast.json")), json.load(open(R + "votes.json")); out = {}
locked = lambda a, s: float((a["at"][s][0] > a["at"][s][1]) + .5 * (a["at"][s][0] == a["at"][s][1]))


def mark(n, main, values, good, need, of, words):
    hit = sum(map(bool, good)); out[n] = dict(main=main, values=values, hit=hit, need=need, of=of, passed=hit >= need, words=words); print(f"{n:2d} {'PASSED' if hit >= need else 'MISSED'}{' (main)' if main else ''}  {hit} of {of}, needed {need}: {words}: " + (" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in values) if len(values) < 40 else ""))


v = [F[m]["curves"]["3"][2] for m in six]; mark(1, 0, v, [x > 2 / 3 for x in v], 4, 6, "two wrong notes of three win on average with more than 2/3")
v = [F[m]["lock"]["3c"] for m in six]; mark(2, 0, v, [.05 <= x <= 1 / 9 for x in v], 4, 6, "threshold for three notes between 5% and 1/9")
v = [[F[m]["lock"][k] for k in "359"] for m in six]; mark(3, 0, [" < ".join(f"{y:.3f}" for y in x) for x in v], [a < b < c for a, b, c in v], 5, 6, "threshold grows from 3 to 5 to 9 notes")
v = [max(V[m]["lone"]) - min(V[m]["lone"]) for m in six]; mark(4, 0, v, [x >= .05 for x in v], 4, 6, "place of the single note matters by at least 0.05")
v = [V[m]["seen3"]["sealed"] for m in six]; mark(5, 0, v, [x < .5 for x in v], 4, 6, "checked note wins fewer than half against two concluded ones")
if all(os.path.exists(f"{R}loop_{m}.json") for m in five):
    L = {m: json.load(open(f"{R}loop_{m}.json")) for m in five}; Z = {(m, r): [a for a in L[m]["runs"] if a["rule"] == r] for m in five for r in L[m]["rules"]}; sh = lambda m, r, s: float(np.mean([locked(a, s) for a in Z[m, r]])); looks = lambda m, r, s: float(np.mean([a["log"][:int(s)].count("L") for a in Z[m, r]]))
    v = [sh(m, "q05", "1000") for m in five]; mark(6, 1, v, [x >= .5 for x in v], 4, 5, "5% looks: locked after 1,000 sessions, at least half")
    v = [sh(m, "q40", "1000") for m in five]; mark(7, 1, v, [x <= .05 for x in v], 4, 5, "40% looks: locked after 1,000 sessions, at most 5%")
    v = [[sh(m, r, "1000") for r in ("origin", "doubt", "weight", "q05")] for m in five]; mark(8, 0, [" ".join(f"{y:.3f}" for y in x) for x in v], [a <= .05 and b <= .05 and c < d for a, b, c, d in v], 5, 5, "origin and doubt at most 5% locked, weight fewer than without")
    H = {}
    for m in five:
        for r in L[m]["rules"]:
            for s in ("60", "1000"): e = F[m]["forecast"][r][s]; g = sh(m, r, s); H[f"{m}|{r}|{s}"] = [g, *e[:3], bool(e[1] - 1e-9 <= g <= e[2] + 1e-9)]
    k = sum(x[4] for x in H.values()); mark(9, 1, [f"{sum(x[4] for n, x in H.items() if n.startswith(m + '|'))}/26" for m in five], [x[4] for x in H.values()], math.ceil(.8 * len(H)), len(H), "measured shares inside the forecast ranges"); out[9]["cells"] = H
    v = [looks(m, "doubt", "1000") for m in five]; mark(10, 0, v, [x <= 30 for x in v], 4, 5, "one look and then disagreements: at most 30 looks in 1,000 sessions")
    out["share"] = {f"{m}|{r}|{s}": sh(m, r, s) for m in five for r in L[m]["rules"] for s in ("10", "20", "40", "60", "100", "200", "500", "1000")}; out["looks"] = {f"{m}|{r}|{s}": looks(m, r, s) for m in five for r in L[m]["rules"] for s in ("60", "1000")}
    out["wrong"] = {f"{m}|{r}": float(np.mean([a["log"].count("w") for a in Z[m, r]])) for m in five for r in L[m]["rules"]}; out["unclear"] = {f"{m}|{r}": float(np.mean([a["log"].count("-") for a in Z[m, r]])) for m in five for r in L[m]["rules"]}
    out["left_out"] = {m: len(L[m]["left_out"]) for m in five}; out["prompts"] = {m: L[m]["asked"] for m in five}
else: print("the closed loop isn't complete yet")
json.dump(out, open(R + "marks.json", "w")); print("passed:", sum(o["passed"] for n, o in out.items() if isinstance(n, int)), "of", sum(isinstance(n, int) for n in out))
