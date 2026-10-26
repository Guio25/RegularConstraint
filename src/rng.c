#include "rng.h"

void rng_seed(Rng *r, uint64_t seed) {
    r->s = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 8; i++) rng_next(r); /* scalda lo stato */
}

uint64_t rng_next(Rng *r) {                  /* xorshift64* */
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

int rng_int(Rng *r, int n) {
    return (int)((rng_next(r) >> 11) % (uint64_t)n);
}

double rng_double(Rng *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); /* 2^-53 */
}
