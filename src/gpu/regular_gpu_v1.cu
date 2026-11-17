#include "common.h"
#include "cuda_utils.cuh"
#include "regular.h"
#include "regular_gpu_v0.h"

RegStatus gpu_v1_remove_value(void *ctx, Domains *dom, int i, int j) {
  return REG_OK;
}

extern "C" const RegularImpl regular_gpu_v1 = {
    "regular_gpu_v1",
    gpu_v0_create,
    gpu_v0_filter,
    gpu_v1_remove_value,
    gpu_v0_destroy,
    gpu_timer_start,
    gpu_timer_end,
};
