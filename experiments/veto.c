/* A checked note overrules concluded ones: if at least one look is among the k notes that were read, the conclusion is right, otherwise the majority of the concluded notes decides (coin at a tie). One false first note (it counts as concluded). k different notes are read.
   Usage: veto N T k q seed mark mark ...      prints for every mark: sessions, share of memories with a wrong majority (a tie counts half), looks per memory, wrong conclusions per memory */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline double U(void) { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return (r >> 11) * 0x1.0p-53; }
int main(int c, char **a) {
    if (c < 7) return 1;
    long N = atol(a[1]), T = atol(a[2]); int k = atoi(a[3]); double q = atof(a[4]); uint64_t z = strtoull(a[5], 0, 10); int m = c - 6; double lock[32] = {0}, look[32] = {0}, bad[32] = {0};
    for (int i = 0; i < 4; i++) { z += 0x9e3779b97f4a7c15ULL; uint64_t y = z; y = (y ^ (y >> 30)) * 0xbf58476d1ce4e5b9ULL; y = (y ^ (y >> 27)) * 0x94d049bb133111ebULL; s[i] = y ^ (y >> 31); }
    for (long n = 0; n < N; n++) {
        long L = 0, W = 1, R = 0; int at = 0;      /* looks, wrong and right conclusions */
        for (long t = 1; t <= T; t++) {
            if (U() < q) L++;
            else {
                long l = L, w = W, r = R; int seen = 0, j = 0, h = 0;
                for (int d = 0; d < k && l + w + r > 0; d++) { double u = U() * (l + w + r); if (u < l) { seen = 1; break; } if (u < l + w) { w--; j++; } else r--; h++; }
                int wrong = !seen && (2 * j > h || (2 * j == h && U() < .5)); W += wrong; R += !wrong;
            }
            if (at < m && t == atol(a[6 + at])) { lock[at] += W > L + R ? 1 : W == L + R ? .5 : 0; look[at] += L; bad[at] += W - 1; at++; }
        }
    }
    for (int i = 0; i < m; i++) printf("%s %.6f %.4f %.4f\n", a[6 + i], lock[i] / N, look[i] / N, bad[i] / N);
}
