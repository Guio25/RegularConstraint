#ifndef FreePages_CUH
#define FreePages_CUH
#include <stdint.h>

#include "common.h"
#include "cuda_utils.cuh"

typedef struct {
  uint32_t len;  // Numero di identificativi attualmente disponibili
  uint32_t cap;  // Numero massimo di identificativi
  int lock;      // Lock per accesso concorrente
} FreePagesManager;

typedef struct {
  FreePagesManager *d_managers;  //[0] forward, [1] backward
  uint32_t *d_free_page_ids;     // Array contiguo degli identificativi liberi
  void *d_block_memory;          // Puntatore alla memoria CUDA allocata
} FreePagesPool;

void free_pages_pool_create(FreePagesPool *storage, size_t capacity, int B);

void free_pages_pool_destroy(FreePagesPool *storage);

__device__ __forceinline__ void FreePagesManager_error(int *error_flag) {
  atomicExch(error_flag, 1);
}

__device__ __forceinline__ void free_pages_manager_lock(FreePagesManager *s) {
  while (atomicCAS(&s->lock, 0, 1) != 0) {
  }

  __threadfence();
}

__device__ __forceinline__ void free_pages_manager_unlock(FreePagesManager *s) {
  __threadfence();
  atomicExch(&s->lock, 0);
}

__device__ __forceinline__ uint32_t
FreePagesManager_pop(FreePagesManager *s, uint32_t *states) {
  free_pages_manager_lock(s);

  // if (s->len <= 0) CUDA_CHECK(cudaErrorInvalidValue);
  s->len--;
  uint32_t idx = states[s->len];

  free_pages_manager_unlock(s);

  return idx;
}

__device__ __forceinline__ void
FreePagesManager_push(FreePagesManager *s, uint32_t *states, uint32_t idx) {
  free_pages_manager_lock(s);

  // if (idx >= s->cap) CUDA_CHECK(cudaErrorInvalidValue);
  // if (s->len >= s->cap) CUDA_CHECK(cudaErrorInvalidValue);
  states[s->len] = idx;
  s->len++;

  free_pages_manager_unlock(s);
}

#endif