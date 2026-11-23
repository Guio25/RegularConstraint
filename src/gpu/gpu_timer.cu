#include "cuda_utils.cuh"

static cudaEvent_t start_evt = NULL;
static cudaEvent_t stop_evt = NULL;
static double gpu_elapsed = 0.0;

void gpu_timer_start(void) {
  if (!start_evt) {
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));
  }

  gpu_elapsed = 0.0;
}

double gpu_timer_begin(void) {
  if (!start_evt) {
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));
  }

  CUDA_CHECK(cudaEventRecord(start_evt, 0));

  return 0.0;
}

void gpu_timer_accumulate(double *t0) {
  (void)t0;

  CUDA_CHECK(cudaEventRecord(stop_evt, 0));
  CUDA_CHECK(cudaEventSynchronize(stop_evt));

  float milliseconds = 0.0f;

  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_evt, stop_evt));

  gpu_elapsed += (double)milliseconds / 1000.0;
}

double gpu_timer_end(void) { return gpu_elapsed; }