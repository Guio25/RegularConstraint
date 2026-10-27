#include "hashset.h"

#include <stdint.h>
#include <stdlib.h>

#include "common.h"

#define INITIAL_CAP 8

static size_t hash_int(int key, size_t cap) { return (size_t)key % cap; }

void hashset_init(HashSet *set) {
  set->slots = NULL;
  set->cap = 0;
  set->len = 0;
  set->used = 0;
}

void hashset_free(HashSet *set) {
  free(set->slots);
  hashset_init(set);
}

/*
 * Cerca una chiave.
 * Restituisce true se la trova e, se richiesto,
 * scrive la posizione in *pos.
 */
static bool find_key(const HashSet *set, int key, size_t *pos) {
  if (set->cap == 0) return false;

  size_t i = hash_int(key, set->cap);

  for (size_t n = 0; n < set->cap; ++n) {
    const HashSlot *slot = &set->slots[i];

    if (slot->state == EMPTY) return false;

    if (slot->state == OCCUPIED && slot->key == key) {
      if (pos != NULL) *pos = i;
      return true;
    }

    i = (i + 1) % set->cap;
  }

  return false;
}

/*
 * Ricostruisce la tabella con una nuova capacità.
 * Vengono reinseriti solo gli elementi OCCUPIED:
 * i tombstone (DELETED) vengono eliminati.
 */
static void hashset_rehash(HashSet *set, size_t new_cap) {
  HashSlot *new_slots = xcalloc(new_cap, sizeof *new_slots);

  for (size_t i = 0; i < set->cap; ++i) {
    if (set->slots[i].state != OCCUPIED) continue;

    int key = set->slots[i].key;
    size_t j = hash_int(key, new_cap);

    while (new_slots[j].state == OCCUPIED) j = (j + 1) % new_cap;

    new_slots[j].key = key;
    new_slots[j].state = OCCUPIED;
  }

  free(set->slots);
  set->slots = new_slots;
  set->cap = new_cap;
  set->used = set->len;
}

bool hashset_contains(const HashSet *set, int key) {
  return find_key(set, key, NULL);
}

bool hashset_add(HashSet *set, int key) {
  /* Evita duplicati. */
  if (hashset_contains(set, key)) return;

  /* Prima allocazione: la tabella è lazy. */
  if (set->cap == 0) {
    hashset_rehash(set, INITIAL_CAP);
  }

  /*
   * Mantiene used/cap <= circa 0.7.
   * used include anche i DELETED.
   */
  if (set->used >= set->cap - set->cap / 3) {
    if (set->cap > (size_t)-1 / 2) DIE("HashSet capacity overflow");

    hashset_rehash(set, set->cap * 2);
  }

  size_t i = hash_int(key, set->cap);
  size_t first_deleted = (size_t)-1;

  for (size_t n = 0; n < set->cap; ++n) {
    HashSlot *slot = &set->slots[i];

    if (slot->state == DELETED) {
      if (first_deleted == (size_t)-1) first_deleted = i;
    } else if (slot->state == EMPTY) {
      size_t target = (first_deleted != (size_t)-1) ? first_deleted : i;

      if (set->slots[target].state == EMPTY) ++set->used;

      set->slots[target].key = key;
      set->slots[target].state = OCCUPIED;
      ++set->len;
    }

    i = (i + 1) % set->cap;
  }

  /*
   * Caso limite: la tabella non ha slot EMPTY,
   * ma potrebbe avere slot DELETED riutilizzabili.
   */
  if (first_deleted != (size_t)-1) {
    set->slots[first_deleted].key = key;
    set->slots[first_deleted].state = OCCUPIED;
    ++set->len;
    return true;
  }

  return false;
}

bool hashset_remove(HashSet *set, int key) {
  size_t pos;

  if (!find_key(set, key, &pos)) return false;

  set->slots[pos].state = DELETED;
  --set->len;

  return true;
}