#include "cuda_utils.cuh"
#include "freestack.cuh"
#include "regular.h"
#include "regular_common.cuh"

#define PAGE_SIZE 128
#define PAGE_NIL UINT32_MAX

typedef struct {
  uint32_t next_page;
  uint32_t count;
  uint32_t states[PAGE_SIZE];
} PoolPage;

typedef struct {
  uint32_t head;
  uint32_t tail;
  size_t count;
} OverflowQueue;

typedef struct {
  uint32_t page_id;  // ID della pagina raggiunta
  uint32_t page_no;  // Indice logico della pagina nella coda
} WarpPageCursor;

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

  __syncthreads();

  if (blockIdx.y == 0) {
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
  }
  if (blockIdx.y == 1) {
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
    int C,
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
    volatile int *__restrict__ next_count,
    PoolPage *pool,
    uint32_t *d_free_page_ids,
    FreeStack *stack) {
  __shared__ OverflowQueue overflow[2];

  int layer = i + 1;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + C;
  uint8_t current_frontier = 0;

  int tid = threadIdx.x;
  int lane = threadIdx.x & 31;      // threadIdx.x % 32
  int warp = threadIdx.x >> 5;      // threadIdx.x / 32
  int num_warps = blockDim.x >> 5;  // blockDim.x / 32

  if (tid == 0) {
    *current_count = 0;
    overflow[0].head = PAGE_NIL;
    overflow[0].tail = PAGE_NIL;
    overflow[0].count = 0;
    overflow[1].head = PAGE_NIL;
    overflow[1].tail = PAGE_NIL;
    overflow[1].count = 0;
  }

  WarpPageCursor cursor;
  cursor.page_id = PAGE_NIL;
  cursor.page_no = PAGE_NIL;

  __syncthreads();

  for (int qbase = blockIdx.x * blockDim.x; qbase < Q;
       qbase += gridDim.x * blockDim.x) {
    int q = qbase + tid;

    bool predicate = (q < Q && seed_fwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    bool to_shared = predicate && pos < C;
    bool to_overflow = predicate && pos >= C;

    if (to_shared) {
      frontier[current_frontier][pos] = (uint32_t)q;
    }

    __syncthreads();

    if (tid == 0) {
      int overflow_count = (*current_count - C > 0) ? *current_count - C : 0;
      int required_pages = (overflow_count + PAGE_SIZE - 1) / PAGE_SIZE;
      int allocated_pages = overflow[current_frontier].count;

      for (int p = allocated_pages; p < required_pages; p++) {
        uint32_t page_id = freestack_pop(stack, d_free_page_ids);

        pool[page_id].count = 0;
        pool[page_id].next_page = PAGE_NIL;

        if (overflow[current_frontier].head == PAGE_NIL) {
          overflow[current_frontier].head = page_id;
        } else {
          pool[overflow[current_frontier].tail].next_page = page_id;
        }

        overflow[current_frontier].tail = page_id;
        overflow[current_frontier].count++;
      }
    }

    __syncthreads();

    uint32_t overflow_pos = 0;
    uint32_t page_no = 0;
    uint32_t offset = 0;
    if (to_overflow) {
      overflow_pos = pos - C;
      page_no = overflow_pos / PAGE_SIZE;
      offset = overflow_pos % PAGE_SIZE;
    }
    overflow_append_state(
        to_overflow,
        page_no,
        offset,
        (uint32_t)q,
        lane,
        cursor,
        overflow[0],
        pool);
  }

  __syncthreads();

  while (*current_count > 0 && layer < n) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontier][p];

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
          frontier[1 - current_frontier][pos] = q_to_insert;
        }
      }
    }
    __syncthreads();
    ++layer;
    current_frontier = 1 - current_frontier;

    if (tid == 0) {
      *current_count = *next_count;
      *next_count = 0;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void overflow_append_state(
    bool active_in_overflow,
    uint32_t page_no,
    uint32_t offset,
    uint32_t q,
    int lane,
    WarpPageCursor &cursor,
    const OverflowQueue &overflow,
    PoolPage *__restrict__ pool) {
  const unsigned int FULL_MASK = 0xffffffffu;

  unsigned int mask = __ballot_sync(FULL_MASK, active_in_overflow);

  if (mask == 0u) return;

  int leader = __ffs((int)mask) - 1;

  uint32_t base_page_no = 0;
  uint32_t base_page_id = PAGE_NIL;

  if (lane == leader) {
    if (cursor.page_id == PAGE_NIL) {
      base_page_id = overflow.head;
      base_page_no = 0;
    } else {
      base_page_id = cursor.page_id;
      base_page_no = cursor.page_no;
    }

    // Avanza il cursore fino alla prima pagina
    // necessaria a questo warp.
    while (base_page_no < page_no && base_page_id != PAGE_NIL) {
      base_page_id = pool[base_page_id].next_page;

      ++base_page_no;
    }
  }

  // Distribuisce la pagina iniziale a tutto il warp.
  base_page_id = __shfl_sync(FULL_MASK, base_page_id, leader);

  base_page_no = __shfl_sync(FULL_MASK, base_page_no, leader);

  // Tutti i lane aggiornano la propria copia del cursore.
  cursor.page_id = base_page_id;
  cursor.page_no = base_page_no;

  if (active_in_overflow && base_page_id != PAGE_NIL) {
    uint32_t page_id = base_page_id;

    // Con PAGE_SIZE=128 un warp può raggiungere
    // al massimo due pagine consecutive.
    if (page_no == base_page_no + 1u) {
      page_id = pool[base_page_id].next_page;
    }

    if (page_id != PAGE_NIL) {
      pool[page_id].states[offset] = q;
      atomicAdd(&pool[page_id].count, 1u);
    }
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
  uint8_t current_frontier = 0;

  int tid_local = threadIdx.x;
  int lane = threadIdx.x & 31;      // threadIdx.x % 32
  int warp = threadIdx.x >> 5;      // threadIdx.x / 32
  int num_warps = blockDim.x >> 5;  // blockDim.x / 32

  __syncthreads();

  for (int qbase = blockIdx.x * blockDim.x; qbase < Q;
       qbase += gridDim.x * blockDim.x) {
    int q = qbase + tid_local;

    bool predicate = (q < Q && seed_bwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    if (predicate) {
      frontier[current_frontier][pos] = (uint32_t)q;
    }
  }

  __syncthreads();

  while (*current_count > 0 && layer > 0) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontier][p];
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
              frontier[1 - current_frontier][pos] = k;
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
    current_frontier = 1 - current_frontier;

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
