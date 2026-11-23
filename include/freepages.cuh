#ifndef FreePages_CUH
#define FreePages_CUH
#include <assert.h>
#include <stdint.h>

#include "common.h"
#include "cuda_utils.cuh"
#define PAGE_NIL SIZE_MAX

typedef struct {
  size_t len;  // Numero di ID attualmente disponibili
  size_t cap;  // Numero massimo di ID
  int lock;    // Lock per accesso concorrente
} FreePagesManager;

typedef struct {
  FreePagesManager *d_managers;  //[0] forward, [1] backward
  size_t *d_free_page_ids;       // Array contiguo degli ID di pagine free
  void *d_block_memory;          // Puntatore alla memoria CUDA allocata
} FreePagesPool;

void free_pages_pool_create(FreePagesPool *storage, size_t capacity, int B);

void free_pages_pool_destroy(FreePagesPool *storage);

__device__ __forceinline__ void free_pages_manager_lock(
    FreePagesManager *manager) {
  while (atomicCAS(&manager->lock, 0, 1) != 0) {
  }

  __threadfence();
}

__device__ __forceinline__ void free_pages_manager_unlock(
    FreePagesManager *manager) {
  __threadfence();
  atomicExch(&manager->lock, 0);
}

__device__ __forceinline__ size_t
free_pages_manager_pop(FreePagesManager *manager, size_t *free_page_ids) {
  free_pages_manager_lock(manager);

  if (manager->len == 0) {
    free_pages_manager_unlock(manager);
    return PAGE_NIL;
  }
  manager->len--;
  size_t idx = free_page_ids[manager->len];

  free_pages_manager_unlock(manager);

  return idx;
}

__device__ __forceinline__ void free_pages_manager_push(
    FreePagesManager *manager,
    size_t *free_page_ids,
    size_t idx) {
  free_pages_manager_lock(manager);

  assert(idx < manager->cap);
  assert(manager->len < manager->cap);
  free_page_ids[manager->len] = idx;
  manager->len++;

  free_pages_manager_unlock(manager);
}

#endif