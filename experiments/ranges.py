"""How sure are the thresholds of the average readers? The 36 topics are drawn again 2,000 times (likelier word, a tie counts half). Also 15 notes (18 topics), and the critical point for 20,000 sessions. Writes results/ranges.json.
Asked for by the strict reader, looked at afterward. Usage: python ranges.py"""
import json, os, subprocess, sys
import numpy as np
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from forecast import chances
ORDER = ["smollm2-135m", "qwen2.5-0.5b", "qwen3-0.6b", "smollm3-3b", "granite-4.2-3b", "qwen3-4b"]
X = np.linspace(.5, 1, 1001)
def lock(F):
    """F: (draws, k + 1) -> threshold for every draw"""
    k = F.shape[1] - 1; B = np.stack([comb(k, j) * X ** j * (1 - X) ** (k - j) for j in range(k + 1)]); return np.maximum(0, (1 - X / np.maximum(F @ B, 1e-12)).max(1))
if __name__ == "__main__":
    out = {}; r = np.random.default_rng(11)
    for n in ORDER:
        C = json.load(open(f"{HERE}/results/curves_{n}.json")); N = len(C["topics"]); S = {}
        for i, t, p, w in chances(C): S.setdefault((len(p), i), {}).setdefault(p.count("1"), []).append(1. if w > .5 else .5 if w == .5 else 0.)
        A = {k: np.array([[np.mean(S[k, i][j]) for j in range(k + 1)] for i in range(N)]) for k in (3, 5, 9)}; D = r.integers(N, size=(2000, N)); q = {k: lock(A[k][D].mean(1)) for k in A}; o = out[n] = {str(k): [float(lock(A[k].mean(0)[None])[0]), *map(float, np.quantile(q[k], (.025, .975)))] for k in A}
        o["grows"] = float(((q[3] < q[5]) & (q[5] < q[9])).mean()); o["nine_above_three"] = float((q[9] > q[3]).mean())
        have = sorted({j for i in range(N) if (15, i) in S for j in S[15, i]}); m = [np.mean([v for i in range(N) if (15, i) in S for v in S[15, i][j]]) for j in have]; o["15"] = float(lock(np.interp(np.arange(16), have, m)[None])[0]); print(n, {k: np.round(v, 3).tolist() for k, v in o.items()}, "numbers of wrong notes measured with 15:", have)
    src = r'''#include <stdio.h>
#include <stdlib.h>
int main(int c, char **a) { int N = atoi(a[1]), T = atoi(a[2]), S = N + T + 2; double *P = calloc(S, 8), *Q = calloc(S, 8); P[N] = 1; for (int t = 0; t < T; t++) { int n = N + t; double s = 0; for (int w = 0; w <= n + 1; w++) Q[w] = 0; for (int w = 0; w <= n; w++) { double p = P[w]; if (p < 1e-30) continue; double x = (double)w / n, g = 8. / 9 * (3 * x * x - 2 * x * x * x); Q[w + 1] += p * g; Q[w] += p * (1 - g); } for (int w = 0; w <= n + 1; w++) { P[w] = 4L * w >= 3L * (n + 1) ? Q[w] : 0; s += P[w]; } if (t + 1 == 4000 || t + 1 == T) printf("%d %.6f\n", t + 1, s); } }
'''
    open(HERE + "/work/stay.c", "w").write(src); subprocess.run(["cc", "-O3", "-o", HERE + "/work/stay", HERE + "/work/stay.c"], check=True); s = subprocess.run([HERE + "/work/stay", "50", "20000"], capture_output=True, text=True, check=True).stdout; out["stay50"] = {l.split()[0]: float(l.split()[1]) for l in s.splitlines()}; print("50 wrong notes, q = 1/9, share stays at 3/4 or above:", out["stay50"])
    json.dump(out, open(HERE + "/results/ranges.json", "w"))
