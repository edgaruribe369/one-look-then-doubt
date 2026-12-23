"""All exact numbers of the theory part, written to results/theory.json. No simulation here. About 20 seconds."""
import json, math, os, time
import numpy as np
from scipy.integrate import quad
from urn import threshold, f_majority, exact, wrong_majority, fixed_points, _reads3
HERE = os.path.dirname(os.path.abspath(__file__)); t0 = time.time(); out = {}

# 1. thresholds
out["k"] = {}
for k in (1, 3, 5, 7, 9, 11, 15, 21, 51, 101, 1001, 10001):
    q, x = threshold(k); out["k"][k] = dict(q=q, x=x, per_look=None if q == 0 else (1 - q) / q, lead=0.5 - 0.5 * math.sqrt(math.log(k) / k))

# 2. one false first note, majority of three: chance that the wrong notes still have the majority after T sessions
Q = [0.0, 0.01, 0.02, 0.05, 0.08, 0.1, 1 / 9, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]; TS = (20, 50, 60, 100, 200, 500, 1000, 2000, 5000, 10000)
def track(q, T, k=3, stop=None):
    """like urn.exact, but keeps only the chance of a wrong majority after every session. Notes that are certainly out of reach are cut off, which is what makes it fast"""
    p = np.array([0., 1.]); n = 1; L = [1.0]
    for t in range(T):
        g = (1 - q) * _reads3(n); new = np.zeros(n + 2); new[:-1] = p * (1 - g); new[1:] += p * g; p = new; n += 1; L.append(wrong_majority(p))
        if stop is not None and L[-1] < stop: break
    return L
out["locked"] = {}; out["half"] = {}; out["five"] = {}
for q in Q:
    T = 10000 if q in (0.05, 0.1, 1 / 9, 0.15, 0.2) else 4000; L = track(q, T, stop=0.0005); out["locked"][f"{q:.4f}"] = {t: (L[t] if t < len(L) else 0.0) for t in TS if t < len(L) or L[-1] < 0.0005}
    first = lambda v: next((t for t, y in enumerate(L) if y <= v), None); out["half"][f"{q:.4f}"], out["five"][f"{q:.4f}"] = first(.5), first(.05)
    print(f"q={q:.3f}", {t: round(v, 4) for t, v in out["locked"][f'{q:.4f}'].items()}, "half", first(.5), "5%", first(.05), round(time.time() - t0, 1), flush=True)

# 3. how far must the memory grow until the typical path has fallen from all notes wrong to half of them
out["growth"] = {f"{q:.4f}": math.exp(quad(lambda x: 1 / (x - (1 - q) * (3 * x * x - 2 * x ** 3)), .5, 1, limit=400)[0]) for q in (.12, .13, .15, .2, .25, .3, .4, .5)}
print("growth", {k: round(v, 1) for k, v in out["growth"].items()})

# 4. the look rate at which a false first note is outvoted with 95% after T sessions
def need(T, level=.05):
    a, b = 0.05, 0.9
    for _ in range(12):
        m = (a + b) / 2; L = track(m, T)[-1]; a, b = (m, b) if L > level else (a, m)
    return b
out["need"] = {T: need(T) for T in (20, 50, 100, 200, 500, 1000)}; print("needed look rate", out["need"], round(time.time() - t0, 1))

# 5. exactly at 1/9: never below three quarters, against the bound of the theorem
def above(N, W, T, q=1 / 9):
    p = np.zeros(N + 1); p[W] = 1.; n = N
    for t in range(T):
        g = (1 - q) * f_majority(3, np.arange(n + 1) / n); new = np.zeros(n + 2); new[:-1] = p * (1 - g); new[1:] += p * g; n += 1; new[4 * np.arange(n + 1) < 3 * n] = 0; p = new
    return float(p.sum())
out["touch"] = {f"{N}": dict(exact={T: above(N, N, T) for T in (1000, 4000)}, bound=1 - math.exp(-2 / 9 * N / 16)) for N in (10, 50, 100, 200)}; print("touch", out["touch"], round(time.time() - t0, 1))

# 6. window of the last m notes: rate of the lifetime, and the exact mean lifetime if a random note is forgotten
def rate(q, k=3):
    g = lambda x: (1 - q) * f_majority(k, x); a, b = fixed_points(q); return quad(lambda x: math.log((1 - x) * g(x) / (x * (1 - g(x)))), a, b)[0]
def life_random(m, q, k=3):
    s = np.arange(m + 1); g = (1 - q) * f_majority(k, s / m); up, down = g * (1 - s / m), (1 - g) * s / m; lp = np.zeros(m + 1); lp[2:] = np.cumsum(np.log(up[1:-1]) - np.log(down[2:])); total = 0.
    tail = np.logaddexp.accumulate(lp[1:][::-1])[::-1]; return float(np.exp(tail - lp[1:] - np.log(down[1:])).sum())
out["rate"] = {f"{q:.3f}": rate(q) for q in (.001, .01, .02, .03, .05, .08, .1)}; out["rate0"] = 3 * math.log(2) - 1.5 * math.log(3)
out["life_random"] = {f"{q:.3f}": {m: life_random(m, q) for m in (5, 10, 20, 40, 80, 160, 320)} for q in (.02, .05, .08, .1, .15)}
print("rates", {k: round(v, 4) for k, v in out["rate"].items()}, "q->0:", round(out["rate0"], 4)); print({q: {m: f"{v:.3g}" for m, v in d.items()} for q, d in out["life_random"].items()})
out["seconds"] = time.time() - t0; json.dump(out, open(f"{HERE}/results/theory.json", "w"), indent=1); print(round(time.time() - t0, 1), "s")
