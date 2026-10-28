#ifndef HASHSET_H
#define HASHSET_H
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>

typedef enum { EMPTY, OCCUPIED, DELETED } SlotState;

_Static_assert(EMPTY == 0);

typedef struct {
  int key;
  SlotState state;
} HashSlot;

typedef struct {
  HashSlot *slots;
  size_t cap;  /* Numero totale di slot */
  size_t len;  /* Numero di elementi presenti */
  size_t used; /* Slot OCCUPIED + DELETED */
} HashSet;

/* Inserisce un elemento. False se fallisce un'allocazione. */
void hashset_add(HashSet *set, int key);

/* Rimuove un elemento. True se era presente. */
bool hashset_remove(HashSet *set, int key);

/* Verifica se un elemento è presente. */
bool hashset_contains(const HashSet *set, int key);

/* Inizializza e libera un insieme. */
void hashset_init(HashSet *set);
void hashset_free(HashSet *set);

#endif