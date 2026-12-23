/* The exact chain for three notes: chance that a false first note still has the majority (a tie counts half) after T sessions, for one look rate q. No simulation.
   Reading: up to three different notes, a coin decides a tie of two. Usage: chain q T mark mark ... */
#include <stdio.h>
#include <stdlib.h>
int main(int c, char **a) {
    double q = atof(a[1]); long T = atol(a[2]); double *p = calloc(T + 3, sizeof *p); p[1] = 1; int i = 3;
    for (long n = 1; n <= T; n++) {      /* n notes before the session */
        double d = n >= 3 ? 1.0 / ((double)n * (n - 1) * (n - 2)) : 0, carry = 0;
        for (long w = 0; w <= n; w++) {
            double r = n - w, f = n >= 3 ? (w * (w - 1.0) * (w - 2.0) + 3.0 * w * (w - 1.0) * r) * d : (double)w / n, up = p[w] * (1 - q) * f;      /* one or two notes: w/n (a tie of two is a coin) */
            p[w] = p[w] - up + carry; carry = up;
        }
        p[n + 1] = carry;
        if (i < c && n == atol(a[i])) { double s = 0; for (long w = 0; w <= n + 1; w++) s += 2 * w > n + 1 ? p[w] : 2 * w == n + 1 ? p[w] / 2 : 0; printf("%ld %.12g\n", n, s); i++; }
    }
}
