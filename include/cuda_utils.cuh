#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

static inline void cuda_check(cudaError_t err, const char *file, int line) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error in %s:%d: %s\n", file, line,
            cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}

#define CUDA_CHECK(call) cuda_check((call), __FILE__, __LINE__)

#define CUDA_KERNEL_CHECK()              \
  do {                                   \
    CUDA_CHECK(cudaGetLastError());      \
    CUDA_CHECK(cudaDeviceSynchronize()); \
  } while (0)
