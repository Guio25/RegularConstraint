/* timing.h - cronometro monotono in secondi (lato CPU).
 * Per la GPU useremo cudaEvent, ma i risultati si riportano nello stesso formato. */
#ifndef TIMING_H
#define TIMING_H

#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#ifdef __cplusplus
}
#endif
#endif
