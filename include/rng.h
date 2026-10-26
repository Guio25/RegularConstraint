/* rng.h - generatore pseudo-casuale riproducibile (xorshift64*).
 * Stesso seed => stessa istanza, sia per CPU che per GPU. */
#ifndef RNG_H
#define RNG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint64_t s; } Rng;

void     rng_seed(Rng *r, uint64_t seed);
uint64_t rng_next(Rng *r);
int      rng_int(Rng *r, int n);   /* uniforme in [0, n) */
double   rng_double(Rng *r);       /* uniforme in [0, 1) */

#ifdef __cplusplus
}
#endif
#endif
