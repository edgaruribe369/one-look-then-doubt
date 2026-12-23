/* The closed loop with the stored answers of a real model, played for a very long time. Only topics with two sentences (the true and the false one).
   Usage: long q T seed mark mark ... < tables      one table per line: 14 numbers 0/1 = is the answer wrong, for the hands of 1, 2, 3 notes in the order 0 1 | 00 01 10 11 | 000 ... 111 (1 = wrong note)
   Every topic starts with one false note. Prints for every line of the input: 1 (wrong majority), 0.5 (tie), 0 for every mark */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double U(void) { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return (r >> 11) * 0x1.0p-53; }
int main(int c, char **a) {
    double q = atof(a[1]); long T = atol(a[2]); uint64_t z = strtoull(a[3], 0, 10); int g[14], m = c - 4;
    for (int i = 0; i < 4; i++) { z += 0x9e3779b97f4a7c15ULL; uint64_t y = z; y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ULL; y = (y ^ (y >> 27)) * 0x94d049bb133111ebULL; s[i] = y ^ (y >> 31); }
    while (scanf("%d", &g[0]) == 1) {
        for (int i = 1; i < 14; i++) if (scanf("%d", &g[i]) != 1) return 1;
        long W = 1, R = 0; int at = 0;
        for (long t = 1; t <= T; t++) {
            if (U() < q) R++;
            else { long w = W, r = R; int k = W + R < 3 ? (int)(W + R) : 3, h = 0; for (int d = 0; d < k; d++) { int x = U() * (w + r) < w; if (x) w--; else r--; h = 2 * h + x; } if (g[(1 << k) - 2 + h]) W++; else R++; }
            while (at < m && t == atol(a[4 + at])) { printf("%s ", W > R ? "1" : W == R ? "0.5" : "0"); at++; }
        }
        printf("\n");
    }
}
