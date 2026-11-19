#ifndef FREESTACK_CUH
#define FREESTACK_CUH

#include <stdint.h>

typedef struct {
  uint32_t len;  // Numero di slot liberi disponibili
  uint32_t cap;  // Capacità massima
  int lock;      // Spinlock
} FreeStack;

typedef struct {
  FreeStack *d_stacks;        // Due descrittori device
  uint32_t *d_free_page_ids;  // Unico array contiguo di pagine libere sia per
                              // backward che per forward
  uint32_t cap;               // Capacità per direzione
} FreeStackStorage;

void freestack_create(FreeStackStorage *storage, uint32_t capacity, int B);

void freestack_destroy(FreeStackStorage *storage);

__device__ __forceinline__ void freestack_lock(FreeStack *s) {
  while (atomicCAS(&s->lock, 0, 1) != 0) {
  }

  __threadfence();
}

__device__ __forceinline__ void freestack_unlock(FreeStack *s) {
  __threadfence();
  atomicExch(&s->lock, 0);
}

__device__ __forceinline__ int
freestack_pop(FreeStack *s, uint32_t *states, uint32_t *idx) {
  freestack_lock(s);

  int success = 0;

  if (s->len > 0) {
    s->len--;
    *idx = states[s->len];
    success = 1;
  }

  freestack_unlock(s);

  return success;
}

__device__ __forceinline__ int
freestack_push(FreeStack *s, uint32_t *states, uint32_t idx) {
  freestack_lock(s);

  int success = 0;

  if (idx < s->cap && s->len < s->cap) {
    states[s->len] = idx;
    s->len++;
    success = 1;
  }

  freestack_unlock(s);

  return success;
}

#endif