"""The memory as an urn. One topic, two answers: right or wrong. In every session the agent looks at reality with probability q and writes a right note, or it reads k of its notes and writes down what most of them say.
Exact calculations, no simulation: thresholds, fixed points, and the exact distribution of the number of wrong notes after any number of sessions."""
import math
import numpy as np
from math import comb


def majority(k):
    """F[j]: chance of a wrong conclusion if j of the k notes are wrong. Ties (even k) by a coin."""
    return [0.0 if 2 * j < k else 1.0 if 2 * j > k else 0.5 for j in range(k + 1)]


def poly(F):
    """Coefficients (lowest power first) of f(x) = sum_j C(k,j) x^j (1-x)^(k-j) F[j]. Only for small k."""
    k = len(F) - 1
    c = [0.0] * (k + 1)
    for j, v in enumerate(F):
        for i in range(k - j + 1):
            c[j + i] += v * comb(k, j) * comb(k - j, i) * (-1) ** i
    return np.array(c)


def f_of(F, x):
    """The same f(x), stable for every k."""
    from scipy.stats import binom
    k = len(F) - 1
    x = np.asarray(x, float)
    return (binom.pmf(np.arange(k + 1), k, x[..., None]) * np.asarray(F)).sum(-1)


def f_majority(k, x):
    from scipy.special import betainc
    m = (k + 1) // 2
    return betainc(m, k - m + 1, x)      # P(Bin(k,x) >= m)


def threshold(k):
    """q*(k) = 1 - 1/max f(x)/x for the majority of k, and the place x of the maximum."""
    if k == 1:
        return 0.0, None
    from scipy.optimize import brentq
    m = (k + 1) // 2
    # derivative of f/x is zero where x f'(x) = f(x), f'(x) = k C(k-1,m-1) x^(m-1) (1-x)^(k-m)
    lc = math.log(k) + math.lgamma(k) - math.lgamma(m) - math.lgamma(k - m + 1)
    d = lambda x: math.exp(lc + m * math.log(x) + (k - m) * math.log1p(-x)) - f_majority(k, x)
    x = brentq(d, 0.5 + 1e-12, 1 - 1e-12, xtol=1e-15) if d(0.5 + 1e-12) > 0 else None
    return 1 - x / f_majority(k, x), x


def reads(k, n):
    """Matrix-free helper: for a memory with n notes, the chance of a wrong conclusion for W = 0..n wrong notes, if the agent reads min(k, n) different notes and follows their majority (coin at a tie)."""
    from scipy.stats import hypergeom
    r = min(k, n)
    W = np.arange(n + 1)
    F = majority(r)
    out = np.zeros(n + 1)
    for j in range(r + 1):
        if F[j]:
            out += F[j] * hypergeom.pmf(j, n, W, r)
    return out


def _reads3(n):
    """reads(3, n) in closed form, fast."""
    W = np.arange(n + 1, dtype=float)
    if n >= 3:
        R = n - W
        return (W * (W - 1) * (W - 2) + 3 * W * (W - 1) * R) / (n * (n - 1.0) * (n - 2.0))
    return reads(3, n)


def exact(k, q, T, start=(1, 0), rule=None, every=()):
    """Exact distribution of W after T sessions. start = (wrong, right) notes at the beginning. rule(n) may replace the majority: it returns the chance of a wrong conclusion for W = 0..n."""
    w0, r0 = start
    n = w0 + r0
    p = np.zeros(n + 1)
    p[w0] = 1.0
    out = {}
    for t in range(1, T + 1):
        g = (1 - q) * (rule(n) if rule else _reads3(n) if k == 3 else reads(k, n))
        new = np.zeros(n + 2)
        new[:-1] = p * (1 - g)
        new[1:] += p * g
        p = new
        n += 1
        if t in every:
            out[t] = p.copy()
    return (p, out) if every else p


def wrong_majority(p):
    """Chance that more than half of the notes are wrong (an exact half counts half)."""
    n = len(p) - 1
    W = np.arange(n + 1)
    return float(p[2 * W > n].sum() + 0.5 * p[2 * W == n].sum())


def fixed_points(q):
    """Majority of three: the two shares of wrong notes at which conclusions and checks balance."""
    d = 9 - 8 / (1 - q)
    return None if d < 0 else ((3 - math.sqrt(d)) / 4, (3 + math.sqrt(d)) / 4)


if __name__ == "__main__":
    import time
    t = time.time()
    for k in (1, 3, 5, 7, 9, 11, 15, 21, 51, 101, 1001, 10001, 100001, 1000001):
        q, x = threshold(k)
        z = math.sqrt(math.log(k / (2 * math.pi))) if k > 7 else float("nan")
        Q = 0.5 * math.erfc(z / math.sqrt(2)) if k > 7 else float("nan")
        lead = 0.5 * math.sqrt(math.log(k) / k) if k > 1 else float("nan")
        print(k, f"q*={q:.6f}", "x=", None if x is None else round(x, 4), f"gap={0.5-q:.6f} leading={lead:.6f} ratio={(0.5-q)/lead if lead==lead else float('nan'):.3f}  refined={(z/math.sqrt(k)+Q)/2:.6f}")
    print("closed form k=5:", 1 - 1 / (lambda x: 10 * x**2 - 15 * x**3 + 6 * x**4)((45 - math.sqrt(105)) / 48))
    for T in (50, 100, 200, 500, 1000, 2000, 4000):
        print(T, [(q, round(wrong_majority(exact(3, q, T)), 4)) for q in (0, .01, .02, .05, .08, 1 / 9, .15, .2, .25, .3, .4)])
    print(round(time.time() - t, 1), "s")
