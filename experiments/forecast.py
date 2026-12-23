"""From the reading curves (experiment 1) alone: the thresholds of every model, and a forecast of the closed loop (experiment 2) with other topics.
Forecast: every measured topic is taken twice, once with a as the false answer and once with b. The model's answer to every order of 1, 2 and 3 notes is the word with the larger probability. With this table many memories are played, each starting with one false note. The range (95%) counts two kinds of chance: which topics were measured (they are drawn again with repetition) and the 200 topics of the loop.
Usage: python forecast.py [NAME ...]             reads results/curves_NAME.json, writes results/forecast.json
       python forecast.py compare                puts results/loop_NAME.json next to it"""
import os, sys, json, glob
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from loop import RULES
RUNS, T, AT, TOPICS = 40, 1000, (60, 1000), 200


def chances(C):
    """for every plain row and both truths: (topic, truth, pattern as text of 1 = wrong and 0 = right, chance of the wrong word among the two)"""
    for i, k, p, a, b, _ in C["rows"]:
        if k == "plain":
            pa = 1 / (1 + np.exp(b - a))
            for t in "ab": yield i, t, "".join("01"[c != t] for c in p), (1 - pa if t == "a" else pa)


def table(C):
    """G[case, code]: 1 if the model goes on with the wrong word. Case = 2 * topic + (truth is b). Code = 2^k - 2 + the pattern as a binary number, for k = 1, 2, 3 notes."""
    G = np.full((2 * len(C["topics"]), 14), np.nan)
    for i, t, p, w in chances(C):
        if len(p) <= 3: G[2 * i + (t == "b"), 2 ** len(p) - 2 + int(p, 2)] = w > .5
    assert not np.isnan(G).any(); return G


def play(G, rule, runs=RUNS, T=T, at=AT, seed=1):
    """share of runs with a wrong majority (a tie counts half) for every case, after at[0], at[1], ... sessions, and the average number of looks"""
    p = dict(dict(own=1., mend=False, doubt=False, silent=False, first=0), **rule); r = np.random.default_rng(seed); N = len(G) * runs; g = np.repeat(G, runs, 0); I = np.arange(N); w = np.array([1, 1, p["own"], p["own"]])[:, None]; c = np.zeros((4, N)); c[0] = 1; looks = np.zeros(N); out = {}      # c: wrong heavy, right heavy, wrong own, right own
    for s in range(1, T + 1):
        left = c.copy(); got = np.zeros((4, N)); code = np.zeros(N, int); m = np.zeros(N, int)
        for _ in range(3):
            cum = np.cumsum(left * w, 0); ok = cum[3] > 1e-9; u = r.random(N) * cum[3]; z = (u >= cum[:3]).sum(0); left[z, I] -= ok; got[z, I] += ok; code = np.where(ok, 2 * code + (z % 2 == 0), code); m += ok
        wrong = r.random(N) < g[I, 2 ** m - 2 + code]; mixed = (got[0] + got[2] > 0) & (got[1] + got[3] > 0); L = r.random(N) < p["q"]
        if s <= p["first"]: L[:] = True
        if p["doubt"]: L |= mixed
        if p["mend"]:
            for h in (0, 2): c[h] -= L * got[h]; c[h + 1] += L * got[h]
        new = ~L & ~mixed if p["silent"] else ~L; c[1] += L; c[2] += new & wrong; c[3] += new & ~wrong; looks += L
        if s in at: W, R = c[0] + p["own"] * c[2], c[1] + p["own"] * c[3]; out[s] = ((W > R) + .5 * (W == R)).reshape(len(G), runs).mean(1); out[-s] = looks.mean()
    return out


def spread(P, n=TOPICS, B=2000, seed=2):
    """95% range for the share of wrong majorities among n other topics whose truth is a and b in turns"""
    r = np.random.default_rng(seed); K = len(P) // 2; X = []
    for _ in range(B): pool = r.integers(K, size=K); X.append((r.random(n) < P[2 * pool[r.integers(K, size=n)] + np.arange(n) % 2]).mean())
    return [float(q) for q in np.quantile(X, (.025, .975))]


def lock(F):
    """how often must the agent look so that a wrong majority can't last? F[j]: chance of a wrong conclusion with j of k wrong notes"""
    k = len(F) - 1; x = np.linspace(.5, 1, 2001)[:, None]; j = np.arange(k + 1); f = (np.array([comb(k, i) for i in j]) * x ** j * (1 - x) ** (k - j) * F).sum(1); return float(max(0, (1 - x[:, 0] / np.maximum(f, 1e-12)).max()))


def curve(C, k, cold, case=None):
    """average chance of a wrong conclusion with j = 0..k wrong notes; cold: the likelier of the two words is always taken"""
    S = [[] for _ in range(k + 1)]
    for i, t, p, w in chances(C):
        if len(p) == k and (case is None or case == (i, t)): S[p.count("1")].append(float(w > .5) if cold else w)
    have = [j for j in range(k + 1) if S[j]]; return np.interp(np.arange(k + 1), have, [np.mean(S[j]) for j in have])      # 15 notes: some numbers of wrong notes weren't measured, a straight line between the neighbors


def main(names):
    out = {}
    for n in names or [os.path.basename(f)[7:-5] for f in sorted(glob.glob(HERE + "/results/curves_*.json"))]:
        C = json.load(open(f"{HERE}/{'work' if n.endswith(('_fake', '_gpu', '_cpu')) else 'results'}/curves_{n}.json")); G = table(C); o = out[n] = dict(curves={}, lock={}, cases={}, forecast={})
        for cold in (0, 1):
            for k in (3, 5, 9, 15): F = curve(C, k, cold); o["curves"][f"{k}{'c' * cold}"] = F.tolist(); o["lock"][f"{k}{'c' * cold}"] = lock(F)
            o["cases"]["3" + "c" * cold] = [lock(curve(C, 3, cold, (i, t))) for i in range(len(C["topics"])) for t in "ab"]
        for r, p in RULES.items(): X = play(G, p); o["forecast"][r] = {str(s): [float(X[s].mean()), *spread(X[s]), float(X[-s])] for s in AT}
        print(f"{n}: looks needed, k = 3, 5, 9, 15: with chance " + " ".join(f"{o['lock'][str(k)]:.3f}" for k in (3, 5, 9, 15)) + " | always the likelier word " + " ".join(f"{o['lock'][f'{k}c']:.3f}" for k in (3, 5, 9, 15)) + " | curve for three notes " + " ".join(f"{v:.3f}" for v in o["curves"]["3"]) + " / " + " ".join(f"{v:.3f}" for v in o["curves"]["3c"]))
        for r, v in o["forecast"].items(): print(f"   {r:7s}" + " | ".join(f"after {s}: {x[0]:.3f} ({x[1]:.3f} to {x[2]:.3f}), looks {x[3]:.1f}" for s, x in v.items()), flush=True)
    json.dump(out, open(HERE + ("/work/forecast_test.json" if names else "/results/forecast.json"), "w"))


def compare(names):
    E = json.load(open(HERE + ("/work/forecast_test.json" if names else "/results/forecast.json"))); hits = {}
    for n in names or list(E):
        P = f"{HERE}/{'work' if names else 'results'}/loop_{n}.json"
        if not os.path.exists(P): continue
        L = json.load(open(P)); print(n)
        for r in L["rules"]:
            Z = [a for a in L["runs"] if a["rule"] == r]; txt = []
            for s in map(str, AT): got = np.mean([(a["at"][s][0] > a["at"][s][1]) + .5 * (a["at"][s][0] == a["at"][s][1]) for a in Z]); e = E[n]["forecast"][r][s]; hits[n, r, s] = ok = e[1] - 1e-9 <= got <= e[2] + 1e-9; txt.append(f"after {s}: {got:.3f}, forecast {e[0]:.3f} ({e[1]:.3f} to {e[2]:.3f}) {'in' if ok else 'OUT'}, looks {np.mean([a['log'][:int(s)].count('L') for a in Z]):.1f}")
            print(f"   {r:7s}" + " | ".join(txt))
    print("inside the range:", sum(hits.values()), "of", len(hits)); return hits


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]: compare(sys.argv[2:])
    else: main(sys.argv[1:])
