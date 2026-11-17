/* timing.h - cronometro monotono in secondi (lato CPU).*/
#ifndef TIMING_H
#define TIMING_H

#include <time.h>

static inline double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#endif
