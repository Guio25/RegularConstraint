
#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

#include <stdio.h>

#define GPU_ALIGNMENT ((size_t)256)

static inline void cuda_check(cudaError_t err, const char *file, int line) {
  if (err != cudaSuccess) {
    fprintf(
        stderr,
        "CUDA error in %s:%d: %s\n",
        file,
        line,
        cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) cuda_check((call), __FILE__, __LINE__)

__device__ __forceinline__ static int
warp_aggregated_reserve(int *counter, bool predicate, int lane) {
  const unsigned int FULL_MASK = 0xffffffffu;

  unsigned int mask = __ballot_sync(FULL_MASK, predicate);

  if (mask == 0) return -1;

  int leader = __ffs(mask) - 1;

  int count = __popc(mask);

  int base = 0;

  if (lane == leader) base = atomicAdd(counter, count);

  base = __shfl_sync(FULL_MASK, base, leader);

  unsigned lower_mask = (1u << lane) - 1u;
  int rank = __popc(mask & lower_mask);

  return base + rank;
}

#endif