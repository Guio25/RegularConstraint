#include <assert.h>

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
  uint32_t page_n;   // Indice logico della pagina nella coda
} WarpPageCursor;

__device__ __forceinline__ void release_overflow_queue(
    int tid,
    OverflowQueue &queue,
    PoolPage *pool,
    uint32_t *d_free_page_ids,
    FreeStack *stack);

__device__ __forceinline__ void overflow_append_state(
    bool active_in_overflow,
    uint32_t page_n,
    uint32_t offset,
    uint32_t q,
    int lane,
    WarpPageCursor &cursor,
    const OverflowQueue &overflow,
    PoolPage *__restrict__ pool);

__device__ __forceinline__ void enqueue_next_state(
    bool inserted,
    uint32_t q_to_insert,
    int lane,
    int tid,
    volatile int *next_count,
    uint32_t *next_frontier,
    int C,
    OverflowQueue &queue,
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack,
    WarpPageCursor &write_cursor);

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
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack);

__device__ void cascade_backward_v1(
    int i,
    int Q,
    int C,
    int m,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_bwd,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint8_t *__restrict__ supp,
    uint32_t *__restrict__ frontiers,
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack);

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
    int C,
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
    int *__restrict__ qcount,
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack) {
  extern __shared__ uint32_t frontiers[];
  if (blockIdx.y == 0) {
    cascade_backward_v1(
        i,
        Q,
        C,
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
        pool,
        free_page_ids,
        stack);
  }
  if (blockIdx.y == 1) {
    cascade_forward_v1(
        i,
        Q,
        C,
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
        pool,
        free_page_ids,
        stack);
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
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack) {
  __shared__ OverflowQueue overflow[2];
  __shared__ int current_count;
  __shared__ int next_count;

  int layer = i + 1;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + C;
  uint8_t current_frontier = 0;

  int tid = threadIdx.x;
  int lane = threadIdx.x & 31;      // threadIdx.x % 32
  int warp = threadIdx.x >> 5;      // threadIdx.x / 32
  int num_warps = blockDim.x >> 5;  // blockDim.x / 32

  assert(blockDim.x % 32 == 0);

  if (tid == 0) {
    current_count = 0;
    next_count = 0;
    overflow[0].head = PAGE_NIL;
    overflow[0].tail = PAGE_NIL;
    overflow[0].count = 0;
    overflow[1].head = PAGE_NIL;
    overflow[1].tail = PAGE_NIL;
    overflow[1].count = 0;
  }

  WarpPageCursor read_cursor;
  read_cursor.page_id = PAGE_NIL;
  read_cursor.page_n = PAGE_NIL;

  WarpPageCursor write_cursor;
  write_cursor.page_id = PAGE_NIL;
  write_cursor.page_n = PAGE_NIL;

  __syncthreads();

  for (int qbase = blockIdx.x * blockDim.x; qbase < Q;
       qbase += gridDim.x * blockDim.x) {
    int q = qbase + tid;

    bool predicate = (q < Q && seed_fwd[q] != 0);
    enqueue_next_state(
        predicate,
        (uint32_t)q,
        lane,
        tid,
        &current_count,
        frontier[current_frontier],
        C,
        overflow[current_frontier],
        pool,
        free_page_ids,
        stack,
        write_cursor);
  }

  write_cursor.page_id = PAGE_NIL;
  write_cursor.page_n = PAGE_NIL;

  while (current_count > 0 && layer < n) {
    for (int pbase = 0; pbase < current_count; pbase += num_warps) {
      int p = pbase + warp;
      bool valid_q = (p < current_count);
      uint32_t q = 0;
      if (valid_q) {
        if (p < C) {
          q = frontier[current_frontier][p];
        } else {
          uint32_t overflow_pos = (uint32_t)(p - C);

          uint32_t page_n = overflow_pos / PAGE_SIZE;
          uint32_t offset = overflow_pos % PAGE_SIZE;

          if (read_cursor.page_id == PAGE_NIL) {
            read_cursor.page_id = overflow[current_frontier].head;
            read_cursor.page_n = 0;

            assert(read_cursor.page_id != PAGE_NIL);
          }

          while (read_cursor.page_n < page_n) {
            assert(read_cursor.page_id != PAGE_NIL);
            uint32_t next_page = pool[read_cursor.page_id].next_page;
            assert(next_page != PAGE_NIL);

            read_cursor.page_id = next_page;
            read_cursor.page_n++;
          }

          assert(read_cursor.page_id != PAGE_NIL);
          assert(pool[read_cursor.page_id].count > offset);

          q = pool[read_cursor.page_id].states[offset];
        }
      }
      for (int jbase = 0; jbase < m; jbase += 32) {
        int j = jbase + lane;
        bool inserted = false;
        bool removed = false;
        uint32_t q_to_insert = 0;
        if (j < m) {
          int q_dst = delta[(size_t)q * m + j];

          if (q_dst >= 0 && q_dst < Q) {
            size_t supp_idx = ((size_t)layer * m + j) * Q + q;

            if (supp[supp_idx]) {
              supp[supp_idx] = 0;
              removed = true;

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
        unsigned removed_mask = __ballot_sync(0xffffffffu, removed);

        int removed_count = __popc(removed_mask);

        if (removed_count > 0) {
          int leader = __ffs(removed_mask) - 1;

          if (lane == leader) {
            atomicSub(&outdeg[(size_t)layer * Q + q], removed_count);
          }
        }

        enqueue_next_state(
            inserted,
            q_to_insert,
            lane,
            tid,
            &next_count,
            frontier[1 - current_frontier],
            C,
            overflow[1 - current_frontier],
            pool,
            free_page_ids,
            stack,
            write_cursor);
      }
    }
    release_overflow_queue(
        tid, overflow[current_frontier], pool, free_page_ids, stack);

    ++layer;
    current_frontier = 1 - current_frontier;

    if (tid == 0) {
      current_count = next_count;
      next_count = 0;
    }
    __syncthreads();
    read_cursor.page_id = PAGE_NIL;
    read_cursor.page_n = PAGE_NIL;

    write_cursor.page_id = PAGE_NIL;
    write_cursor.page_n = PAGE_NIL;
    __syncthreads();
  }
  release_overflow_queue(
      tid, overflow[current_frontier], pool, free_page_ids, stack);

  release_overflow_queue(
      tid, overflow[1 - current_frontier], pool, free_page_ids, stack);
}

__device__ __forceinline__ void release_overflow_queue(
    int tid,
    OverflowQueue &queue,
    PoolPage *pool,
    uint32_t *d_free_page_ids,
    FreeStack *stack) {
  __syncthreads();

  if (tid == 0) {
    uint32_t page_id = queue.head;

    while (page_id != PAGE_NIL) {
      uint32_t next_page = pool[page_id].next_page;
      // Restituisco la pagina al pool globale.
      freestack_push(stack, d_free_page_ids, page_id);

      page_id = next_page;
    }

    queue.head = PAGE_NIL;
    queue.tail = PAGE_NIL;
    queue.count = 0;
  }

  __syncthreads();
}

__device__ __forceinline__ void overflow_append_state(
    bool active_in_overflow,
    uint32_t page_n,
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

  uint32_t base_page_n = 0;
  uint32_t base_page_id = PAGE_NIL;

  if (lane == leader) {
    if (cursor.page_id == PAGE_NIL) {
      base_page_id = overflow.head;
      base_page_n = 0;
    } else {
      base_page_id = cursor.page_id;
      base_page_n = cursor.page_n;
    }

    // Avanza il cursore fino alla prima pagina
    // necessaria a questo warp.
    while (base_page_n < page_n && base_page_id != PAGE_NIL) {
      base_page_id = pool[base_page_id].next_page;

      ++base_page_n;
    }
  }

  // Distribuisce la pagina iniziale a tutto il warp.
  base_page_id = __shfl_sync(FULL_MASK, base_page_id, leader);
  base_page_n = __shfl_sync(FULL_MASK, base_page_n, leader);

  // Tutti i lane aggiornano la propria copia del cursore.
  cursor.page_id = base_page_id;
  cursor.page_n = base_page_n;

  if (active_in_overflow && base_page_id != PAGE_NIL) {
    uint32_t page_id = base_page_id;

    // Con PAGE_SIZE=128 un warp può raggiungere
    // al massimo due pagine consecutive.
    if (page_n == base_page_n + 1u) {
      page_id = pool[base_page_id].next_page;
    }

    if (page_id != PAGE_NIL) {
      pool[page_id].states[offset] = q;
      atomicAdd(&pool[page_id].count, 1u);
    }
  }
}

__device__ __forceinline__ void enqueue_next_state(
    bool inserted,
    uint32_t q,
    int lane,
    int tid,
    int *count,
    uint32_t *frontier,
    int C,
    OverflowQueue &queue,
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack,
    WarpPageCursor &write_cursor) {
  // Prenotazione univoca della posizione nella frontier.
  int pos = warp_aggregated_reserve((int *)count, inserted, lane);

  bool to_shared = inserted && pos < C;
  bool to_overflow = inserted && pos >= C;

  if (to_shared) {
    frontier[pos] = q;
  }

  // Tutte le prenotazioni devono essere completate
  // prima di calcolare il numero di pagine necessarie.
  __syncthreads();

  if (tid == 0) {
    int overflow_count = *count - C;
    if (overflow_count < 0) overflow_count = 0;

    int required_pages = (overflow_count + PAGE_SIZE - 1) / PAGE_SIZE;

    int allocated_pages = queue.count;

    for (int p = allocated_pages; p < required_pages; ++p) {
      uint32_t page_id = freestack_pop(stack, free_page_ids);

      pool[page_id].count = 0;
      pool[page_id].next_page = PAGE_NIL;

      if (queue.head == PAGE_NIL) {
        queue.head = page_id;
      } else {
        pool[queue.tail].next_page = page_id;
      }

      queue.tail = page_id;
      queue.count++;
    }
  }

  __syncthreads();

  uint32_t overflow_pos = 0;
  uint32_t page_n = 0;
  uint32_t offset = 0;

  if (to_overflow) {
    overflow_pos = (uint32_t)(pos - C);
    page_n = overflow_pos / PAGE_SIZE;
    offset = overflow_pos % PAGE_SIZE;
  }

  // Deve essere chiamata da tutti i lane del warp.
  overflow_append_state(
      to_overflow, page_n, offset, q, lane, write_cursor, queue, pool);

  __syncthreads();
}

__device__ void cascade_backward_v1(
    int i,
    int Q,
    int C,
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
    PoolPage *pool,
    uint32_t *free_page_ids,
    FreeStack *stack) {
  __shared__ int current_count;
  __shared__ int next_count;
  __shared__ int max_pred_degree;

  __shared__ OverflowQueue overflow[2];

  int layer = i;

  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + C;

  uint8_t current_frontier = 0;

  int tid = threadIdx.x;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int num_warps = blockDim.x >> 5;

  assert(blockDim.x % 32 == 0);

  if (tid == 0) {
    current_count = 0;
    next_count = 0;
    max_pred_degree = 0;

    overflow[0].head = PAGE_NIL;
    overflow[0].tail = PAGE_NIL;
    overflow[0].count = 0;

    overflow[1].head = PAGE_NIL;
    overflow[1].tail = PAGE_NIL;
    overflow[1].count = 0;
  }

  WarpPageCursor read_cursor;
  read_cursor.page_id = PAGE_NIL;
  read_cursor.page_n = PAGE_NIL;

  WarpPageCursor write_cursor;
  write_cursor.page_id = PAGE_NIL;
  write_cursor.page_n = PAGE_NIL;

  __syncthreads();

  // --------------------------------------------------
  // 1. Costruzione della frontier iniziale
  // --------------------------------------------------

  for (int qbase = blockIdx.x * blockDim.x; qbase < Q;
       qbase += gridDim.x * blockDim.x) {
    int q = qbase + tid;

    bool predicate = (q < Q && seed_bwd[q] != 0);

    enqueue_next_state(
        predicate,
        (uint32_t)q,
        lane,
        tid,
        &current_count,
        frontier[current_frontier],
        C,
        overflow[current_frontier],
        pool,
        free_page_ids,
        stack,
        write_cursor);
  }

  write_cursor.page_id = PAGE_NIL;
  write_cursor.page_n = PAGE_NIL;

  // --------------------------------------------------
  // 2. Propagazione backward
  // --------------------------------------------------

  while (current_count > 0 && layer > 0) {
    // Ogni round assegna uno stato a ogni warp.
    // pbase è uniforme in tutto il block.
    for (int pbase = 0; pbase < current_count; pbase += num_warps) {
      if (tid == 0) {
        max_pred_degree = 0;
      }

      __syncthreads();

      int p = pbase + warp;

      bool valid_state = (p < current_count);

      uint32_t q = 0;

      if (valid_state) {
        if (p < C) {
          q = frontier[current_frontier][p];

        } else {
          uint32_t overflow_pos = (uint32_t)(p - C);

          uint32_t page_n = overflow_pos / PAGE_SIZE;
          uint32_t offset = overflow_pos % PAGE_SIZE;

          if (read_cursor.page_id == PAGE_NIL) {
            read_cursor.page_id = overflow[current_frontier].head;
            read_cursor.page_n = 0;

            assert(read_cursor.page_id != PAGE_NIL);
          }

          while (read_cursor.page_n < page_n) {
            assert(read_cursor.page_id != PAGE_NIL);
            uint32_t next_page = pool[read_cursor.page_id].next_page;
            assert(next_page != PAGE_NIL);

            read_cursor.page_id = next_page;
            read_cursor.page_n++;
          }

          assert(read_cursor.page_id != PAGE_NIL);
          assert(pool[read_cursor.page_id].count > offset);

          q = pool[read_cursor.page_id].states[offset];
        }
      }

      // Tutti i lane dello stesso warp hanno lo stesso q.
      size_t begin = 0;
      size_t end = 0;

      if (valid_state) {
        begin = __ldg(&pred_offset[q]);
        end = __ldg(&pred_offset[q + 1]);
        assert(end >= begin);
      }
      size_t degree = end - begin;
      // Il lane 0 di ogni warp comunica il proprio
      // numero di predecessori al block.
      if (lane == 0) {
        atomicMax(&max_pred_degree, (int)degree);
      }

      __syncthreads();

      // Tutti i warp eseguono lo stesso numero di round.
      int rounds = max_pred_degree / 32 + (max_pred_degree % 32 != 0);

      // ------------------------------------------------
      // 3. Elaborazione dei predecessori
      // ------------------------------------------------

      for (int r = 0; r < rounds; ++r) {
        size_t pred_q = begin + (size_t)lane + (size_t)r * 32;

        bool has_pred = valid_state && pred_q < end;

        bool inserted = false;
        uint32_t q_to_insert = 0;

        if (has_pred) {
          uint2 entry = __ldg(&pred_entries[pred_q]);

          uint32_t j = entry.x;
          uint32_t k = entry.y;

          size_t supp_idx = ((size_t)(layer - 1) * m + j) * Q + k;

          if (supp[supp_idx]) {
            // Rimozione dell'arco k -> q.
            supp[supp_idx] = 0;
            atomicSub(&indeg[(size_t)layer * Q + q], 1);
            int old_outdeg = atomicSub(&outdeg[(size_t)(layer - 1) * Q + k], 1);
            int old_qcount = atomicSub(&qcount[(size_t)(layer - 1) * m + j], 1);

            // Il nodo k non ha più archi uscenti:
            // diventa un nuovo nodo della frontier.
            if (old_outdeg == 1 && layer > 1) {
              inserted = true;
              q_to_insert = k;
            }

            // Il valore j non ha più supporti.
            if (old_qcount == 1) {
              domains[(size_t)(layer - 1) * m + j] = 0;

              atomicSub(&domains_size[layer - 1], 1);
            }
          }
        }

        // Tutti i thread del block chiamano questa funzione.
        // Le barriere interne sono sicure perché rounds è
        // uniforme per tutto il block.
        enqueue_next_state(
            inserted,
            q_to_insert,
            lane,
            tid,
            &next_count,
            frontier[1 - current_frontier],
            C,
            overflow[1 - current_frontier],
            pool,
            free_page_ids,
            stack,
            write_cursor);
      }

      __syncthreads();
    }

    // --------------------------------------------------
    // 4. Rilascio delle pagine della frontier consumata
    // --------------------------------------------------

    release_overflow_queue(
        tid, overflow[current_frontier], pool, free_page_ids, stack);

    // --------------------------------------------------
    // 5. Scambio delle frontier
    // --------------------------------------------------

    current_frontier = 1 - current_frontier;
    --layer;

    if (tid == 0) {
      current_count = next_count;
      next_count = 0;
    }

    __syncthreads();

    // Reinizializzazione dei cursori.
    read_cursor.page_id = PAGE_NIL;
    read_cursor.page_n = PAGE_NIL;

    write_cursor.page_id = PAGE_NIL;
    write_cursor.page_n = PAGE_NIL;

    __syncthreads();
  }

  // --------------------------------------------------
  // 6. Pulizia finale
  // --------------------------------------------------

  release_overflow_queue(
      tid, overflow[current_frontier], pool, free_page_ids, stack);

  release_overflow_queue(
      tid, overflow[1 - current_frontier], pool, free_page_ids, stack);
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
