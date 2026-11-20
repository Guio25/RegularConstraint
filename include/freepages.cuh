#ifndef FreePages_CUH
#define FreePages_CUH
#include <stdint.h>

#include "common.h"

typedef struct {
  uint32_t len;  // Numero di identificativi attualmente disponibili
  uint32_t cap;  // Numero massimo di identificativi
  int lock;      // Lock per accesso concorrente
} FreePagesManager;

typedef struct {
  FreePagesManager *d_stacks;  // Stack device: [0] forward, [1] backward
  uint32_t *d_free_page_ids;   // Array contiguo degli identificativi liberi
  void *d_block_memory;        // Puntatore alla memoria CUDA allocata
} FreePagesPool;

void free_pages_pool_create(FreePagesPool *storage, uint32_t capacity, int B);

void free_pages_pool_destroy(FreePagesPool *storage);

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

  if (s->len <= 0) {
    DIE("free list node length less than zero");
  }
  s->len--;
  uint32_t idx = states[s->len];

  free_pages_manager_unlock(s);

  return idx;
}

__device__ __forceinline__ void
FreePagesManager_push(FreePagesManager *s, uint32_t *states, uint32_t idx) {
  free_pages_manager_lock(s);

  if (idx >= s->cap) {
    DIE("idx out of bound from free node list");
  }
  if (s->len >= s->cap) {
    DIE("free node lits length greater than capacity allocated");
  }
  states[s->len] = idx;
  s->len++;

  free_pages_manager_unlock(s);
}

#endif