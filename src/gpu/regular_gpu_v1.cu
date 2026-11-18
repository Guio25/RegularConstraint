#include "cuda_utils.cuh"
#include "regular.h"
#include "regular_common.cuh"

__global__ static void cascade_v1(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const uint8_t *__restrict__ seed_bwd,
    const int *__restrict__ delta,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount);

__device__ void cascade_forward_v1(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const int *__restrict__ delta,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint8_t *__restrict__ supp,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count);

__device__ void cascade_backward_v1(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_bwd,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count);

// Policy per la nuova versione (es. V1) con griglia e kernel differenti
struct CascadeV1Policy {
  static void launch(int i, int Q, int m, int n, Ctx *c, int threads) {
    int num_blocks = ...;
    size_t shared_bytes = ...;

    cascade_v1<<<num_blocks, threads, shared_bytes>>>(
        i, Q, m, n, c->d_domains, c->d_domsize, c->d_seed_fwd, c->d_seed_bwd, );
  }
};

static RegStatus gpu_v1_remove_value(void *p, Domains *dom, int i, int j) {
  return gpu_remove_value_generic<CascadeV1Policy>(p, dom, i, j);
}

__global__ static void cascade_v1(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const uint8_t *__restrict__ seed_bwd,
    const int *__restrict__ delta,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount) {
  extern __shared__ uint32_t frontiers[];
  __shared__ int current_count;
  __shared__ int next_count;

  int tid = threadIdx.x;

  if (tid == 0) {
    current_count = 0;
    next_count = 0;
  }
  int B = gridDim.x / 2;
  int direction = blockIdx.x / B;

  __syncthreads();

  if (direction == 0) {
    cascade_backward_v1(
        i,
        Q,
        m,
        domains,
        domains_size,
        seed_bwd,
        pred_offset,
        pred_entries,
        supp,
        outdeg,
        indeg,
        qcount,
        frontiers,
        &current_count,
        &next_count);
  } else {
    cascade_forward_v1(
        i,
        Q,
        m,
        n,
        domains,
        domains_size,
        seed_fwd,
        delta,
        outdeg,
        indeg,
        qcount,
        supp,
        frontiers,
        &current_count,
        &next_count);
  }
}

__device__ void cascade_forward_v1(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const int *__restrict__ delta,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint8_t *__restrict__ supp,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count) {
  int layer = i + 1;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + Q;
  uint8_t current_frontiers = 0;

  int tid_local = threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int num_warps = blockDim.x / 32;
  int B = gridDim.x / 2;
  int local_block = blockIdx.x % B;

  int q_begin = (int)((size_t)Q * local_block / B);
  int q_end = (int)((size_t)Q * (local_block + 1) / B);

  __syncthreads();

  for (int qbase = q_begin; qbase < q_end; qbase += blockDim.x) {
    int q = qbase + tid_local;

    bool predicate = (q < Q && seed_fwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    if (predicate) {
      frontier[current_frontiers][pos] = (uint32_t)q;
    }
  }

  __syncthreads();

  while (*current_count > 0 && layer < n) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontiers][p];

      for (int jbase = 0; jbase < m; jbase += 32) {
        int j = jbase + lane;
        bool inserted = false;
        bool removed = false;
        uint32_t q_to_insert = 0;
        if (j < m) {
          int q_dst = delta[(size_t)q * m + j];

          if (q_dst >= 0 || q_dst < Q) {
            size_t supp_idx = ((size_t)layer * m + j) * Q + q;

            if (supp[supp_idx]) {
              supp[supp_idx] = 0;
              removed = true;

              unsigned removed_mask = __ballot_sync(0xffffffffu, removed);

              int removed_count = __popc(removed_mask);

              if (removed_count > 0) {
                int leader = __ffs(removed_mask) - 1;

                if (lane == leader) {
                  atomicSub(&outdeg[(size_t)layer * Q + q], removed_count);
                }
              }

              int old_indeg =
                  atomicSub(&indeg[(size_t)(layer + 1) * Q + q_dst], 1);
              int old_qcount = atomicSub(&qcount[(size_t)layer * m + j], 1);

              if (old_indeg == 1 && layer + 1 < n) {
                inserted = true;
                q_to_insert = (uint32_t)q_dst;
              }

              if (old_qcount == 1) {
                domains[(size_t)layer * m + j] = 0;
                atomicSub(&domains_size[layer], 1);
              }
            }
          }
        }
        int pos = warp_aggregated_reserve((int *)next_count, inserted, lane);

        if (inserted) {
          frontier[1 - current_frontiers][pos] = q_to_insert;
        }
      }
    }
    __syncthreads();
    ++layer;
    current_frontiers = 1 - current_frontiers;

    if (tid_local == 0) {
      *current_count = *next_count;
      *next_count = 0;
    }
    __syncthreads();
  }
}

__device__ void cascade_backward_v1(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_bwd,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count) {
  int layer = i;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + Q;
  uint8_t current_frontiers = 0;

  int tid_local = threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int num_warps = blockDim.x / 32;
  int B = gridDim.x / 2;
  int local_block = blockIdx.x % B;

  int q_begin = (int)((size_t)Q * local_block / B);
  int q_end = (int)((size_t)Q * (local_block + 1) / B);

  __syncthreads();

  for (int qbase = q_begin; qbase < q_end; qbase += blockDim.x) {
    int q = qbase + tid_local;

    bool predicate = (q < Q && seed_bwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    if (predicate) {
      frontier[current_frontiers][pos] = (uint32_t)q;
    }
  }

  __syncthreads();

  while (*current_count > 0 && layer > 0) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontiers][p];
      size_t begin = __ldg(&pred_offset[q]);
      size_t end = __ldg(&pred_offset[q + 1]);

      for (size_t pred_q = begin + lane; pred_q < end; pred_q += 32) {
        uint2 entry = __ldg(&pred_entries[pred_q]);

        uint32_t j = entry.x;
        uint32_t k = entry.y;
        size_t supp_idx = ((size_t)(layer - 1) * m + j) * Q + k;

        if (supp[supp_idx]) {
          supp[supp_idx] = 0;

          atomicSub(&indeg[(size_t)layer * Q + q], 1);

          int old_outdeg = atomicSub(&outdeg[(size_t)(layer - 1) * Q + k], 1);

          if (old_outdeg == 1) {
            int pos = atomicAdd((int *)next_count, 1);

            if (pos < Q) {
              frontier[1 - current_frontiers][pos] = k;
            }
          }
          int old_qcount = atomicSub(&qcount[(size_t)(layer - 1) * m + j], 1);

          if (old_qcount == 1) {
            domains[(size_t)(layer - 1) * m + j] = 0;
            atomicSub(&domains_size[layer - 1], 1);
          }
        }
      }
    }

    __syncthreads();

    --layer;
    current_frontiers = 1 - current_frontiers;

    if (tid_local == 0) {
      *current_count = *next_count;
      *next_count = 0;
    }
    __syncthreads();
  }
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
