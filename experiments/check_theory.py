"""Tries to break the theorems of the paper with small exact calculations and direct simulation of single sessions. Every line says what was compared and how far apart the two sides are.
Usage: python check_theory.py [part ...]      (parts: curve bound touch drift window ruin origin rate fair overrule)"""
import itertools, json, math, os, sys, time
import numpy as np
from math import comb
from urn import threshold, f_majority
HERE = os.path.dirname(os.path.abspath(__file__)); r = np.random.default_rng(5); t0 = time.time(); ok = True


def say(name, good, text):
    global ok; ok &= bool(good); print(("ok   " if good else "WRONG") + f" {name}: {text}  ({time.time()-t0:.1f} s)", flush=True)


f3 = lambda x: 3 * x * x - 2 * x ** 3


def curve():
    d = max(abs((f_majority(k + 2, x) - f_majority(k, x)) - comb(k, (k + 1) // 2) * (x * (1 - x)) ** ((k + 1) // 2) * (2 * x - 1)) for k in (1, 3, 5, 9, 21) for x in r.random(20)); say("two more notes, equation (4)", d < 1e-12, f"largest difference {d:.1e}")
    x = np.linspace(.5, 1, 400001); d = max(abs(threshold(k)[0] - (1 - (x / f_majority(k, x)).min())) for k in (3, 5, 9, 101)); say("thresholds against a fine grid", d < 1e-9, f"largest difference {d:.1e}")
    q = [threshold(k)[0] for k in range(3, 400, 2)]; say("threshold rises with every pair of notes up to k = 399", all(b > a for a, b in zip(q, q[1:])) and q[-1] < .5, f"{q[0]:.4f} ... {q[-1]:.4f}")
    R = [(.5 - threshold(k)[0]) / (.5 * math.sqrt(math.log(k) / k)) for k in (101, 1001, 10001, 100001, 1000001)]; say("leading term, ratio at k = 10^2 ... 10^6", abs(R[-1] - 1) < .03, " ".join(f"{v:.4f}" for v in R))
    e = 0
    for n in range(3, 40):
        for W in range(n + 1): x = W / n; a = (comb(W, 3) + comb(W, 2) * (n - W)) / comb(n, 3); e = max(e, abs(a - f3(x) - x * (1 - x) * (2 * x - 1) * (3 * n - 2) / ((n - 1) * (n - 2))))
    say("three different notes among n, formula in the appendix", e < 1e-12, f"largest difference {e:.1e}")


def chain(q, n0, W0, T, kill=None, f=f3):
    """exact law of W, the same note may be read twice. kill: paths with a share <= kill are removed"""
    p = np.zeros(n0 + 1); p[W0] = 1; n = n0
    for _ in range(T):
        g = (1 - q) * f(np.arange(n + 1) / n); z = np.zeros(n + 2); z[:-1] = p * (1 - g); z[1:] += p * g; n += 1; p = z
        if kill is not None: p[np.arange(n + 1) <= kill * n + 1e-12] = 0
    return p


def bound():
    worst = 0
    for q, n0, W0 in ((.15, 1, 1), (.2, 3, 3), (.3, 5, 4), (.5, 2, 1)):
        for T in (10, 100, 1000): p = chain(q, n0, W0, T); n = n0 + T; c = (1 - q) * 9 / 8; m = (p * np.arange(n + 1)).sum() / n; worst = max(worst, m / (math.exp(c / n0) * W0 / n0 * (n / n0) ** (c - 1)))
    say("Theorem 1(a): mean share against its bound", worst <= 1, f"largest ratio {worst:.3f} (must stay below 1)")


def touch():
    worst = 9
    for N, W0 in ((8, 8), (20, 18), (40, 34), (100, 80), (200, 160), (400, 310)):
        x = W0 / N; e = chain(1 / 9, N, W0, 1500, kill=.75).sum(); b = 1 - math.exp(-2 / 9 * N * (x - .75) ** 2); worst = min(worst, e - b)
    say("Theorem 2: chance to stay above 3/4 minus the bound", worst >= 0, f"smallest difference {worst:.4f} (must not be negative)")


def drift():
    """one session is played many times from random states, and the average of (new wrong weight) - x (new weight) is compared with the formula of the proof"""
    B = 400000; Z = []
    for _ in range(6):
        x, q, w, u, rr = r.random(), .5 * r.random(), r.random(), r.random(), .5 + .5 * r.random(); j = r.binomial(3, x, B); look = r.random(B) < q; wrong = j >= 2; mixed = (j == 1) | (j == 2); f = f3(x)
        cases = dict(plain=(np.where(look, -x, wrong - x), (1 - q) * f - x), weights=(np.where(look, -x, w * wrong - x * w), w * (1 - q) * (f - x) - q * x), silent=(np.where(look, -x, np.where(mixed, 0, wrong - x)), (1 - q) * f - x),
                     correction=(np.where(look, -j - x, wrong - x), (1 - q) * (f - x) - 4 * q * x), unreliable=(np.where(look, (r.random(B) > rr) - x, wrong - x), (1 - q) * f + q * (1 - rr) - x))
        l2 = look | (mixed & (r.random(B) < u)); cases["disagreement"] = (np.where(l2, -x, wrong - x), (1 - q) * (x ** 3 + 3 * (1 - u) * x * x * (1 - x)) - x)
        for n, (s, d) in cases.items(): Z.append((abs(s.mean() - d) / (s.std() / math.sqrt(B) + 1e-12), n))
    z = max(Z); say("drift formulas of all house rules, 36 comparisons", z[0] < 4, f"largest deviation {z[0]:.1f} standard errors ({z[1]})")
    x = np.linspace(1e-4, 1, 200001); bad = 0
    for u in np.linspace(0, 1, 41):
        M = ((x ** 3 + 3 * (1 - u) * x * x * (1 - x)) / x).max(); a = 1 - 1 / M; b = 0 if u >= 1 / 3 else 1 - 4 * (2 - 3 * u) / (9 * (1 - u) ** 2); bad = max(bad, abs(a - b))
    say("Proposition 5: threshold as a function of u", bad < 1e-7, f"largest difference {bad:.1e}")
    M = 9 / 8; q = 1 / 33; d = ((1 - q) * (f3(x) - x) - 4 * q * x) / x; say("Proposition 6: at 1/33 the largest drift is zero", abs(d.max()) < 1e-9, f"{d.max():.1e}")
    h = lambda s: max((f3(v) - v) / (f3(v) - (1 - s)) for v in np.linspace(.500001, 1, 20001)); say("Proposition 8: from 1/9 to 1/3", abs(h(1) - 1 / 9) < 1e-6 and abs(h(.500001) - 1 / 3) < 1e-3, f"{h(1):.5f} {h(.500001):.5f}")


def window():
    worst = life = 0
    for m, q in ((4, .02), (7, .05), (9, .05), (10, .1)):
        g = (1 - q) * f3(np.arange(m + 1) / m); g[0] = .013; psi = np.ones(m + 1)
        for i in range(m): psi[i + 1] = psi[i] * g[i] / (1 - g[i + 1])
        S = np.array(list(itertools.product((0, 1), repeat=m))); c = S.sum(1); v = psi[c]; v /= v.sum(); new = np.zeros(len(S)); num = S @ (1 << np.arange(m)[::-1]); assert (num == np.arange(len(S))).all()
        for y in (0, 1): to = ((num << 1) & (len(S) - 1)) | y; np.add.at(new, to, v * np.where(y, g[c], 1 - g[c]))      # the oldest (first) note goes, the new one comes last
        worst = max(worst, abs(new - v).max()); rnd = np.zeros(len(S))
        for pos in range(m):
            for y in (0, 1): bit = 1 << (m - 1 - pos); to = (num & ~bit) | (bit * y); np.add.at(rnd, to, v / m * np.where(y, g[c], 1 - g[c]))
        worst = max(worst, abs(rnd - v).max()); s = max(1, math.ceil(m * (3 - math.sqrt(9 - 8 / (1 - q))) / 4)) if q < 1 / 9 else 1; pi = np.bincount(c, v); start = np.where(c > s, v, 0); start /= start.sum(); p = start.copy()
        for t in range(1, 41):
            z = np.zeros(len(S))
            for y in (0, 1): to = ((num << 1) & (len(S) - 1)) | y; np.add.at(z, to, p * np.where(y, g[c], 1 - g[c]))
            z[c <= s] = 0; p = z; life = max(life, (1 - p.sum()) / (t * pi[s] / pi[s + 1:].sum()))
    say("Proposition 7: the law stays as it is, oldest or random note overwritten", worst < 1e-14, f"largest change {worst:.1e}"); say("Proposition 7: chance to fall within t sessions against t pi(s)/pi(>s)", life <= 1 + 1e-12, f"largest ratio {life:.3f} (must not exceed 1)")


def ruin():
    e = 0
    for q in (.2, .35, .45):
        for d in (1, 3): p = np.zeros(4001); p[d] = 1; lost = 0
        for d in (1, 3):
            p = np.zeros(4001); p[d] = 1; lost = 0.
            for _ in range(1900): z = np.zeros(4001); z[1:] += p[:-1] * (1 - q); z[:-1] += p[1:] * q; lost += z[0]; z[0] = 0; p = z
            e = max(e, abs(lost - (q / (1 - q)) ** d))
    say("Theorem 3(c): gambler's ruin after 1900 sessions", e < .01, f"largest difference {e:.4f}")


def fair():
    x = np.linspace(.5, 1, 2001); worst = -9; near = 0
    for k in (3, 5, 7, 9, 15):
        j = np.arange(k + 1); B = np.array([comb(k, i) for i in j]) * x[:, None] ** j * (1 - x[:, None]) ** (k - j); fk = f_majority(k, x); q = threshold(k)[0]
        for n in range(400):
            u = r.random((k + 1) // 2) if n % 2 else (r.random((k + 1) // 2) < .5) * 1.; F = np.concatenate([u, 1 - u[::-1]]); f = B @ F; worst = max(worst, (f - fk).max()); near = max(near, (1 - x / np.maximum(f, 1e-300)).max() - q)
    say("Theorem 4: 2,000 random fair readers never lie above the majority on [1/2, 1]", worst < 1e-12 and near <= 1e-9, f"largest excess {worst:.1e}, largest threshold minus q*(k) {near:.1e}")
    d = 0
    for e in np.linspace(0, .6, 61): f = 3 * e * x * (1 - x) ** 2 + 3 * (1 - e) * x * x * (1 - x) + x ** 3; d = max(d, abs(max(0, (1 - x / f).max()) - max(0, (1 - 3 * e) / (9 - 3 * e))))
    say("Theorem 4: (1-3e)/(9-3e)", d < 1e-9, f"largest difference {d:.1e}")
    d = max(abs(f_majority(k - 1, y) - sum(comb(k, i) * y ** i * (1 - y) ** (k - i) * (1 if 2 * i > k else .5 if 2 * i == k else 0) for i in range(k + 1))) for k in (2, 4, 6, 10) for y in r.random(20)); say("an even number of notes with a coin at a tie counts like one note less", d < 1e-12, f"largest difference {d:.1e}")


def overrule():
    """drift of the wrong share at the threshold, and one long simulated comparison (results/veto.json)"""
    z = np.linspace(1e-4, 1, 100001); d = 0
    for k in (3, 5, 9, 21): q = 1 - (1 - threshold(k)[0]) ** (1 / k); d = max(d, abs(((1 - q) ** k * f_majority(k, z) / z).max() - 1))
    V = json.load(open(HERE + "/results/veto.json"))["long"]; a, b = V["3_0.03"], V["3_0.06"]; say("Proposition 3: the largest ratio at its threshold is 1", d < 1e-8, f"{d:.1e}"); say("Proposition 3, simulated from 1,000 to 30,000 sessions: stays at 3%, falls at 6%", a["30000"]["locked"] > .85 and b["30000"]["locked"] < .4, f"{a['1000']['locked']:.2f} -> {a['30000']['locked']:.2f}, {b['1000']['locked']:.2f} -> {b['30000']['locked']:.2f}")


def origin():
    F = json.load(open(HERE + "/results/rules.json"))["rules"]["origin"]["1000"]["wrong"]; say("Proposition 2: wrong conclusions in all, q = 5%", abs(F - 28.5) < .8, f"simulated {F}, formula 28.5")


def rate():
    """the share of wrong notes in a long memory, one path per rule just below and just above its threshold, started with all notes wrong: the sign of the change"""
    out = []
    for name, th, D in (("plain", 1 / 9, lambda x, q: (1 - q) * f3(x) - x), ("weight .3", None, lambda x, q: .3 * (1 - q) * (f3(x) - x) - q * x), ("correction", 1 / 33, lambda x, q: (1 - q) * (f3(x) - x) - 4 * q * x)):
        th = th or .3 / 8 / (1 + .3 / 8); x = np.linspace(.01, 1, 100001); out.append((D(x, th * 1.001) < 0).all() and (D(x, th * .999) > 0).any())
    say("sign of the drift 0.1% above and below the thresholds", all(out), str(out))


if __name__ == "__main__":
    for n in sys.argv[1:] or ("curve", "bound", "touch", "drift", "window", "ruin", "origin", "rate", "fair", "overrule"): globals()[n]()
    print("all right" if ok else "SOMETHING IS WRONG", round(time.time() - t0, 1), "s"); sys.exit(not ok)
