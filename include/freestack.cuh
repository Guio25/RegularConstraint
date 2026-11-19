#ifndef FREESTACK_CUH
#define FREESTACK_CUH
#include <stdint.h>

#include "common.h"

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

__device__ __forceinline__ uint32_t
freestack_pop(FreeStack *s, uint32_t *states) {
  freestack_lock(s);

  if (s->len <= 0) {
    DIE("free list node length less than zero");
  }
  s->len--;
  uint32_t idx = states[s->len];

  freestack_unlock(s);

  return idx;
}

__device__ __forceinline__ void
freestack_push(FreeStack *s, uint32_t *states, uint32_t idx) {
  freestack_lock(s);

  if (idx >= s->cap) {
    DIE("idx out of bound from free node list");
  }
  if (s->len >= s->cap) {
    DIE("free node lits length greater than capacity allocated");
  }
  states[s->len] = idx;
  s->len++;

  freestack_unlock(s);
}

#endif