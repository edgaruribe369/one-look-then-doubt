/* Exact law of a memory under one house rule, no simulation. One false first note, up to three different notes are read, notes shuffled.
   Two programs in one:
   exact line T first q doubt mend mark mark ... < readers      every line of the input is one reader: 9 numbers, the chance of a wrong conclusion for hands of 1, 2, 3 notes with 0, 1, ... wrong ones among them
        the state is the number of wrong notes. first = looks before the first conclusion, doubt = chance of a look when the notes that were read disagree, mend = a look also corrects the notes that were read
   exact plane T q rule w mark mark ...                         a clean majority (coin at a tie), rule = silent | weight | veto. The state is a pair of numbers
        silent: nothing is written when the notes disagree.  weight: concluded notes are drawn with weight w.  veto: a checked note among those read decides, otherwise the majority
   Prints for every mark: sessions, chance of a wrong majority among the notes that count (a tie counts half), expected looks, expected wrong conclusions */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void hands(double n, double w, double h[4]) {      /* chance of 0, 1, 2, 3 wrong among three different notes */
    double r = n - w, c = n * (n - 1) * (n - 2);
    h[0] = r * (r - 1) * (r - 2) / c; h[1] = 3 * w * r * (r - 1) / c; h[2] = 3 * w * (w - 1) * r / c; h[3] = w * (w - 1) * (w - 2) / c;
}

static int line(int c, char **a) {
    int T = atoi(a[2]), first = atoi(a[3]), mend = atoi(a[6]), m = c - 7; double q0 = atof(a[4]), u = atof(a[5]), F[9]; double *P = malloc((T + 9) * 8), *N = malloc((T + 9) * 8), *Q = malloc((T + 9) * 8);
    while (scanf("%lf", &F[0]) == 1) {
        for (int i = 1; i < 9; i++) if (scanf("%lf", &F[i]) != 1) return 1;
        memset(P, 0, (T + 9) * 8); P[1] = 1; double L = 0, B = 0; int at = 0, top = 1;
        for (int n = 1; n <= T; n++) {      /* n notes before the session */
            double q = n <= first ? 1 : q0; int k = n < 3 ? n : 3;
            if (n > 3 && !mend) {      /* the same as below, without branches */
                double r1 = (1 - q) * (1 - u), c = 1. / ((double)n * (n - 1) * (n - 2)), f0 = (1 - q) * F[5] * c, f1 = 3 * r1 * F[6] * c, f2 = 3 * r1 * F[7] * c, f3 = (1 - q) * F[8] * c, l = 0, b = 0, g1 = 3 * (1 - q) * u * c;
                for (int w = 0; w <= top; w++) { double x = w, r = n - w, x1 = x * (x - 1), r2 = r * (r - 1), y = P[w] * (f0 * r2 * (r - 2) + f1 * x * r2 + f2 * x1 * r + f3 * x1 * (x - 2)); Q[w] = y; b += y; l += P[w] * (q + g1 * (x * r2 + x1 * r)); }
                N[0] = P[0] - Q[0]; for (int w = 1; w <= top; w++) N[w] = P[w] - Q[w] + Q[w - 1]; N[top + 1] = Q[top]; L += l; B += b; goto done;
            }
            memset(N, 0, (top + 9) * 8);
            for (int w = 0; w <= top; w++) {
                double p = P[w]; if (p < 1e-300) continue; double h[4] = {0, 0, 0, 0};
                if (n == 1) h[w] = 1; else if (n == 2) h[w] = 1; else hands(n, w, h);
                const double *f = F + (k == 1 ? 0 : k == 2 ? 2 : 5);
                for (int j = 0; j <= k; j++) {
                    double g = p * h[j]; if (g <= 0) continue; double see = q + (1 - q) * (j > 0 && j < k ? u : 0), bad = g * (1 - see) * f[j];
                    L += g * see; B += bad; N[w + 1] += bad; N[w] += g * (1 - see) - bad; N[mend ? w - j : w] += g * see;
                }
            }
        done:;
            double *x = P; P = N; N = x; if (top < T) top++;
            if (at < m && n == atoi(a[7 + at])) { double l = 0; for (int w = 0; w <= n + 1; w++) l += P[w] * (2 * w > n + 1 ? 1 : 2 * w == n + 1 ? .5 : 0); printf("%d %.8f %.6f %.6f\n", n, l, L, B); at++; }
        }
    }
    return 0;
}

static int plane(int c, char **a) {
    int T = atoi(a[2]), m = c - 6, S = T + 3; double q = atof(a[3]), v = atof(a[5]); int silent = !strcmp(a[4], "silent"), veto = !strcmp(a[4], "veto"); double *P = calloc((size_t)S * S, 8), *N = calloc((size_t)S * S, 8), L = 0, B = 0; int at = 0;
    /* silent: x = wrong notes, y = right notes.   weight, veto: x = wrong conclusions, y = right conclusions; the looks are t - x - y, and there is the false first note */
    #define I(x, y) ((size_t)(x) * S + (y))
    P[silent ? I(1, 0) : I(0, 0)] = 1;
    for (int t = 0; t < T; t++) {
        for (int x = 0; x <= t + 2; x++) memset(N + I(x, 0), 0, (t + 3) * 8);
        for (int x = 0; x <= t + 1; x++) for (int y = 0; x + y <= t + 1; y++) {
            double p = P[I(x, y)]; if (p < 1e-17) continue; double bad = 0, good = 0; L += p * q;
            if (silent) {
                double n = x + y, h[4] = {0, 0, 0, 0}; int k = n < 3 ? (int)n : 3;
                if (n < 3) h[x] = 1; else hands(n, x, h);
                good = h[0]; bad = h[k]; if (k == 0) return 1;
                N[I(x, y + 1)] += p * (q + (1 - q) * good); N[I(x + 1, y)] += p * (1 - q) * bad; N[I(x, y)] += p * (1 - q) * (1 - good - bad);
            } else {
                double see = t - x - y;
                if (veto) { double n = t + 1, w = x + 1, l = see; int k = n < 3 ? (int)n : 3;      /* the false first note counts as concluded */
                    if (k == 1) bad = l < 1; else if (k == 2) bad = l > 0 ? 0 : w / 2; else { double r = y, z = n * (n - 1) * (n - 2); bad = (w * (w - 1) * (w - 2) + 3 * w * (w - 1) * r) / z; } }
                else {      /* three draws, one after the other, with weights 1, 1, v, v: false first note, looks, wrong and right conclusions */
                    double n[4] = {1, see, x, y}, g[4] = {1, 1, v, v}; int k = 0; for (int i = 0; i < 4; i++) k += n[i] > 0 && g[i] > 0 ? (int)n[i] : 0; if (k > 3) k = 3;
                    double all = 1 + see + v * (x + y);
                    for (int i = 0; i < 4; i++) { if (n[i] < 1 || g[i] <= 0) continue; double pi = n[i] * g[i] / all; int wi = !(i & 1); if (k == 1) { bad += pi * wi; continue; }
                        double ai = all - g[i]; n[i]--;
                        for (int j = 0; j < 4; j++) { if (n[j] < 1 || g[j] <= 0) continue; double pj = pi * n[j] * g[j] / ai; int wj = wi + !(j & 1); if (k == 2) { bad += pj * wj / 2.; continue; }
                            if (wj == 2) { bad += pj; continue; } if (wj == 0) continue; n[j]--; bad += pj * (n[0] * g[0] + n[2] * g[2]) / (ai - g[j]); n[j]++; }
                        n[i]++; } }
                N[I(x, y)] += p * q; N[I(x + 1, y)] += p * (1 - q) * bad; N[I(x, y + 1)] += p * (1 - q) * (1 - bad);
            }
            B += p * (1 - q) * bad;
        }
        double *z = P; P = N; N = z;
        if (at < m && t + 1 == atoi(a[6 + at])) {
            double l = 0; for (int x = 0; x <= t + 2; x++) for (int y = 0; x + y <= t + 2; y++) { double p = P[I(x, y)]; if (p <= 0) continue; double W = silent ? x : 1 + v * x, R = silent ? y : (t + 1 - x - y) + v * y; l += p * (W > R + 1e-9 ? 1 : W > R - 1e-9 ? .5 : 0); }
            printf("%d %.8f %.6f %.6f\n", t + 1, l, L, B); at++; }
    }
    return 0;
}

int main(int c, char **a) { if (c < 6) return 1; return !strcmp(a[1], "line") ? line(c, a) : plane(c, a); }
