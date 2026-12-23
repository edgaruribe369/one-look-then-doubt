"""Grades marks 11 to 17 of marks2.md from the result files. Written before the closed loop had started. Usage: python grade2.py            writes results/marks2.json"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = HERE + "/results/"; have = lambda f: os.path.exists(R + f); load = lambda f: json.load(open(R + f)); out = {}
FIVE, NEW = ["qwen2.5-0.5b", "qwen3-0.6b", "granite-4.2-3b", "smollm3-3b", "qwen3-4b"], ["llama-3.2-1b", "smollm2-1.7b"]; SIX = ["smollm2-135m"] + FIVE; Q = ["q02", "q05", "q08", "q11", "q15", "q20", "q30", "q40"]
locked = lambda a, s: float((a["at"][s][0] > a["at"][s][1]) + .5 * (a["at"][s][0] == a["at"][s][1]))


def shares(m):
    L = load(f"loop_{m}.json"); Z = {r: [a for a in L["runs"] if a["rule"] == r] for r in L["rules"]}; return {r: {s: float(np.mean([locked(a, s) for a in z])) for s in ("60", "1000")} for r, z in Z.items()}, float(np.mean([a["log"].count("L") for a in Z["doubt"]]))


def mark(n, main, good, words, **v): out[n] = dict(main=main, passed=bool(good), words=words, **v); print(f"{n} {'PASSED' if good else 'MISSED'}{' (main)' if main else ''}  {words}: {v}")


if all(have(f"loop_{m}.json") for m in FIVE):
    F, V = load("forecast.json"), load("rivals.json"); S = {m: shares(m) for m in FIVE}; cells = [(m, r, s) for m in FIVE for r in Q for s in ("60", "1000")]
    d = {n: float(np.mean([abs(S[m][0][r][s] - f(m, r, s)) for m, r, s in cells])) for n, f in (("forecast", lambda m, r, s: F[m]["forecast"][r][s][0]), ("clean", lambda m, r, s: V["clean"][r][s]), ("copy", lambda m, r, s: V["copy"][r][s]))}
    mark(11, 1, d["forecast"] < min(d["clean"], d["copy"]), "mean distance over 80 cells: forecast below both rivals", **d)
    c = [(m, r, S[m][0][r]["1000"], *F[m]["forecast"][r]["1000"][:3]) for m in FIVE for r in ("q15", "q20")]; k = sum(a - 1e-9 <= x <= b + 1e-9 for _, _, x, _, a, b in c); mark(12, 1, k >= 7, "sharp cells inside the ranges, needed 7 of 10", hit=k, cells=c)
if all(have(f"tell_{m}.json") for m in SIX):
    W = {}
    for m in SIX:
        for f, n in ((f"curves_{m}.json", "without"), (f"tell_{m}.json", "with")):
            for k in (3, 5): W[f"{m}|{n}|{k}"] = float(np.mean([.5 if a == b else float((a > b) == (min("ab", key=p.count) == "a")) for _, kind, p, a, b, _ in load(f)["rows"] if kind == "origin" and len(p) == k]))
    w = lambda m, n, k=3: W[f"{m}|{n}|{k}"]; k = sum(w(m, "with") > w(m, "without") for m in SIX); mark(13, 0, k >= 5, "the sentence helps, needed 5 of 6", hit=k, wins=W)
    v = [w(m, "with") for m in ("smollm3-3b", "granite-4.2-3b", "qwen3-4b")]; mark(14, 0, min(v) >= .9, "at least 90% in all three larger models", values=v); v = [w(m, "with") for m in SIX[:3]]; mark(15, 0, sum(x < .9 for x in v) >= 2, "below 90% in at least 2 of the 3 smallest", values=v)
if all(have(f"loop_{m}.json") for m in NEW):
    S2 = {m: shares(m) for m in NEW}; F2 = {m: load(f"forecast_{m}.json") for m in NEW}; H = {f"{m}|{r}|{s}": [S2[m][0][r][s], *F2[m][r][s][:3], bool(F2[m][r][s][1] - 1e-9 <= S2[m][0][r][s] <= F2[m][r][s][2] + 1e-9)] for m in NEW for r in F2[m] for s in ("60", "1000")}; k = sum(x[4] for x in H.values()); mark(16, 1, k >= .8 * len(H), f"new models, inside the ranges, needed {int(np.ceil(.8 * len(H)))} of {len(H)}", hit=k, cells=H)
    V = load("rivals.json"); out["new_distance"] = {n: float(np.mean([abs(S2[m][0][r][s] - f(m, r, s)) for m in NEW for r in Q for s in ("60", "1000")])) for n, f in (("forecast", lambda m, r, s: F2[m][r][s][0]), ("clean", lambda m, r, s: V["clean"][r][s]), ("copy", lambda m, r, s: V["copy"][r][s]))}; print("new models, mean distance over 32 cells (no mark):", out["new_distance"])
    if all(have(f"loop_{m}.json") for m in FIVE): v = {m: [x[0]["doubt"]["1000"], x[1]] for m, x in {**S, **S2}.items()}; mark(17, 0, all(a <= .01 and b <= 25 for a, b in v.values()), "one look, then at disagreements: at most 1% locked and 25 looks in all seven", values=v)
json.dump(out, open(R + "marks2.json", "w")); print("graded:", [k for k in out if isinstance(k, int)])
