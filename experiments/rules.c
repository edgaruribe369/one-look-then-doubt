/* Many memories under one house rule, fast. Every memory starts with one false note; up to three different notes are read, a coin decides a tie.
   Usage: rules N T q w doubt first fix silent seed mark mark ...    w = weight of concluded notes (0: they are never read), doubt = chance of a look when the notes that were read disagree,
   first = so many looks before the first conclusion, fix = a look also turns the wrong ones among the notes that were read into right ones, silent = no new note when they disagree.
   Prints for every mark: sessions, share of memories with a wrong majority among the notes that count (a tie counts half), looks per memory, wrong conclusions per memory, largest number of looks */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double U(void) { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return (r >> 11) * 0x1.0p-53; }
int main(int c, char **a) {
    if (c < 11) return 1;
    long N = atol(a[1]), T = atol(a[2]); double q = atof(a[3]), w = atof(a[4]), doubt = atof(a[5]); int first = atoi(a[6]), fix = atoi(a[7]), silent = atoi(a[8]); uint64_t z = strtoull(a[9], 0, 10); int m = c - 10; long mark[32]; double lock[32] = {0}, look[32] = {0}, bad[32] = {0}, top[32] = {0};
    for (int i = 0; i < 4; i++) { z += 0x9e3779b97f4a7c15ULL; uint64_t y = z; y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ULL; y = (y ^ (y >> 27)) * 0x94d049bb133111ebULL; s[i] = y ^ (y >> 31); }
    for (int i = 0; i < m; i++) mark[i] = atol(a[10 + i]);
    for (long n = 0; n < N; n++) {
        double v[4] = {1, 0, 0, 0}, L = 0, B = 0; int at = 0;      /* wrong heavy, right heavy, wrong concluded, right concluded */
        for (long t = 1; t <= T; t++) {
            double l[4] = {v[0], v[1], v[2], v[3]}; int g[4] = {0, 0, 0, 0}, r = 0;
            for (int d = 0; d < 3; d++) { double tot = l[0] + l[1] + w * (l[2] + l[3]); if (tot < 1e-9) break; double u = U() * tot; int i = u < l[0] ? 0 : (u -= l[0]) < l[1] ? 1 : (u -= l[1]) < w * l[2] ? 2 : 3; if (l[i] < .5) i = l[3] >= .5 && w > 0 ? 3 : l[1] >= .5 ? 1 : l[2] >= .5 && w > 0 ? 2 : 0; l[i]--; g[i]++; r++; }
            int j = g[0] + g[2], mixed = j > 0 && j < r, wrong = 2 * j > r || (2 * j == r && U() < .5), see = U() < q || t <= first || (mixed && doubt > 0 && U() < doubt);
            if (see) { L++; if (fix) { v[0] -= g[0]; v[1] += g[0]; v[2] -= g[2]; v[3] += g[2]; } v[1]++; }
            else if (!(silent && mixed)) { v[wrong ? 2 : 3]++; B += wrong; }
            if (at < m && t == mark[at]) { double W = v[0] + w * v[2], R = v[1] + w * v[3]; lock[at] += W > R ? 1 : W == R ? .5 : 0; look[at] += L; bad[at] += B; if (L > top[at]) top[at] = L; at++; }
        }
    }
    for (int i = 0; i < m; i++) printf("%ld %.6f %.4f %.4f %.0f\n", mark[i], lock[i] / N, look[i] / N, bad[i] / N, top[i]);
}
