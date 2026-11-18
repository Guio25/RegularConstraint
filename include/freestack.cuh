#ifndef FREESTACK_CUH
#define FREESTACK_CUH

#include <stdint.h>

#define FREESTACK_EMPTY 0

typedef struct {
  uint32_t len;  // Numero di slot disponibili
  uint32_t cap;  // Capacità massima
  int lock;      // Spinlock
} FreeStack;

// Struttura host per gestire le allocazioni GPU.

typedef struct {
  FreeStack *d_stacks;   // Due descrittori device
  uint32_t *d_free_ids;  // Unico array contiguo
  uint32_t cap;          // Capacità per direzione
} FreeStackStorage;

// Funzioni host.

void freestack_create(FreeStackStorage *storage, uint32_t capacity, int B);

void freestack_destroy(FreeStackStorage *storage);

// Funzioni device.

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