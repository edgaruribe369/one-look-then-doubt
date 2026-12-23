"""Everything the paper says about experiment 1 (how real models vote), from results/curves_NAME.json. Writes results/votes.json. Usage: python look.py"""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from forecast import chances, curve, lock
ORDER = ["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "granite-4.2-3b", "smollm3-3b", "qwen3-4b"]


def one(C):
    R = [x for x in C["rows"]]; o = {}; pa = lambda a, b: 1 / (1 + math.exp(b - a)); N = len(C["topics"])
    o["mass"] = float(np.mean([math.exp(a) + math.exp(b) for _, _, _, a, b, _ in R])); o["top"] = float(np.mean([max(a, b) == a if False else (w.strip() in (C["topics"][i]["a"], C["topics"][i]["b"])) for i, _, _, _, _, w in R]))
    P = {}      # P[pattern] = average chance of the word that stands for 1 (both truths give the mirror image, so 1 = wrong)
    for i, t, p, w in chances(C): P.setdefault(p, []).append(w)
    o["pattern"] = {p: float(np.mean(v)) for p, v in P.items() if len(p) <= 3}; o["cold"] = {p: float(np.mean(np.array(v) > .5)) for p, v in P.items() if len(p) <= 3}
    # a dissenter against two, by its place: 100, 010, 001
    o["lone"] = [o["pattern"][x] for x in ("100", "010", "001")]; o["lone_cold"] = [o["cold"][x] for x in ("100", "010", "001")]
    # how much each place counts: least squares, log-odds of the wrong word = b0 + b1 z1 + b2 z2 + b3 z3 with z = +1 or -1, average over topics
    X = np.array([[1 if c == "1" else -1 for c in p] for p in P if len(p) == 3 for _ in P[p]], float); Y = np.array([math.log(max(w, 1e-9) / max(1 - w, 1e-9)) for p in P if len(p) == 3 for w in P[p]]); b = np.linalg.lstsq(X, np.clip(Y, -12, 12), rcond=None)[0]; o["pull"] = [float(v) for v in b / b.sum()]
    o["two"] = [o["pattern"]["10"], o["pattern"]["01"]]
    # origins: the lone checked note against 2 or 4 concluded ones, next to the same hand without origins
    for k in (3, 5):
        S, S2 = [], []; plain = {}
        for i, kind, p, a, b_, _ in R:
            if kind == "plain" and len(p) == k: plain.setdefault((i, p), pa(a, b_))
        for i, kind, p, a, b_, _ in R:
            if kind == "origin" and len(p) == k: rare = min("ab", key=p.count); q = pa(a, b_); S.append(q if rare == "a" else 1 - q); z = plain.get((i, p)); S2 += [] if z is None else [z if rare == "a" else 1 - z]
        win = lambda v: float(np.mean(np.where(np.array(v) == .5, .5, np.array(v) > .5))); o[f"seen{k}"] = dict(mean=float(np.mean(S)), sealed=float(np.mean(np.array(S) > .5)), wins=win(S), n=len(S), plain=float(np.mean(S2)), plain_wins=win(S2), plain_n=len(S2))
    for cold in (0, 1):
        for k in (1, 2, 3, 5, 9, 15): F = curve(C, k, cold); o[f"F{k}{'c' * cold}"] = F.tolist(); o[f"q{k}{'c' * cold}"] = lock(F) if k > 2 else None
    # range of the threshold for three notes: topics drawn again with repetition
    r = np.random.default_rng(3); T = {}
    for i, t, p, w in chances(C):
        if len(p) in (3, 5, 9): T.setdefault((len(p), i), []).append((p.count("1"), w))
    A = {}
    for (k, i), v in T.items():
        for cold in (0, 1):
            s = np.zeros(k + 1); c = np.zeros(k + 1)
            for j, w in v: s[j] += (1. if w > .5 else .5 if w == .5 else 0.) if cold else w; c[j] += 1
            A[k, cold, i] = s / c
    for k in (3, 5, 9):
        for cold in (0, 1): M = np.array([A[k, cold, i] for i in range(N)]); o[f"q{k}{'c' * cold}_range"] = [float(v) for v in np.quantile([lock(M[r.integers(N, size=N)].mean(0)) for _ in range(400)], (.025, .975))]
    # ties (equal log-probabilities, 16-bit numbers) count half from here on: h[topic, truth, pattern]
    H = {}
    for i, t, p, w in chances(C):
        if len(p) <= 3: H[i, t, p] = 1. if w > .5 else .5 if w == .5 else 0.
    F = lambda k, j, i=None, t=None: float(np.mean([v for (a, b, p), v in H.items() if len(p) == k and p.count("1") == j and (i is None or a == i) and (t is None or b == t)]))
    o["lone_half"] = [float(np.mean([v for (a, b, p), v in H.items() if p == x])) for x in ("100", "010", "001")]; o["F3h"] = [F(3, j) for j in range(4)]
    a, b, c = o["lone_half"]; e = (a + b + c) / 3; hi, lo = max(a, b, c), min(a, b, c); places = dict(first=(a, c), last=(c, a))      # wrong notes always first: a lone wrong note stands first, a lone right note last
    o["shuffled"] = need3(e, 1 - e); o["order"] = {n: dict(F1=u, F2=1 - v, lasting=need3(u, 1 - v)[0], alive=need3(u, 1 - v)[1]) for n, (u, v) in places.items()}
    for k in (3, 5, 9):      # the same thresholds as the sealed forecast.py, but a tie counts half
        S = [[] for _ in range(k + 1)]
        for i, t, p, w in chances(C):
            if len(p) == k: S[p.count("1")].append(1. if w > .5 else .5 if w == .5 else 0.)
        o[f"q{k}h"] = lock(np.array([np.mean(v) for v in S])); o[f"F{k}half"] = [float(np.mean(v)) for v in S]
    # fairness of single topics: F(1) + F(2) - 1 is 0 for a reader without a favorite word
    d = np.array([F(3, 1, i, "a") + F(3, 2, i, "a") - 1 for i in range(N)]); o["unfair"] = dict(mean=float(np.abs(d).mean()), fair=float((np.abs(d) < 1e-9).mean()), signed=float(d.mean()))
    c3 = [need3(F(3, 1, i, t), F(3, 2, i, t)) for i in range(N) for t in "ab"]; o["cases"] = c3; o["above"] = float(np.mean([x[0] > 1 / 9 + 1e-9 for x in c3])); o["clean"] = float(np.mean([F(3, 1, i, "a") == 0 and F(3, 2, i, "a") == 1 for i in range(N)]))
    return o


GRID = np.linspace(1e-6, 1, 100001)
def need3(F1, F2, F0=0., F3=1.):
    """share of looks that ends (a lasting wrong majority, every wrong note) for a reader of three notes"""
    x = GRID; f = F0 * (1 - x) ** 3 + 3 * F1 * x * (1 - x) ** 2 + 3 * F2 * x * x * (1 - x) + F3 * x ** 3; r = 1 - x / np.maximum(f, 1e-300); return float(max(0, r[x >= .5].max())), float(max(0, r.max()))


if __name__ == "__main__":
    out = {}
    for n in ORDER:
        F = f"{HERE}/results/curves_{n}.json"
        if not os.path.exists(F): continue
        o = out[n] = one(json.load(open(F)))
        print(f"{n:15s} mass {o['mass']:.3f} | F3 " + " ".join(f"{v:.3f}" for v in o["F3"]) + " cold " + " ".join(f"{v:.3f}" for v in o["F3c"]) + f" | q* 3/5/9/15 {o['q3']:.3f} {o['q5']:.3f} {o['q9']:.3f} {o['q15']:.3f} cold {o['q3c']:.3f} {o['q5c']:.3f} {o['q9c']:.3f} {o['q15c']:.3f} range3c {o['q3c_range'][0]:.3f}-{o['q3c_range'][1]:.3f}")
        print("      lone note first/middle/last wins " + " ".join(f"{v:.3f}" for v in o["lone_half"]) + f" | shuffled {o['shuffled'][0]:.3f} | wrong first: lasting {o['order']['first']['lasting']:.3f} alive {o['order']['first']['alive']:.3f}, wrong last: {o['order']['last']['lasting']:.3f} {o['order']['last']['alive']:.3f} | single topics: |F1+F2-1| {o['unfair']['mean']:.3f}, exactly fair {o['unfair']['fair']:.2f}, count votes in every order {o['clean']:.2f}, cases above 1/9 {o['above']:.2f} | checked against 2: {o['seen3']['wins']:.3f} (no origins {o['seen3']['plain_wins']:.3f}), against 4: {o['seen5']['wins']:.3f}")
    json.dump(out, open(HERE + "/results/votes.json", "w"))
