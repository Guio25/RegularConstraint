#include "common.h"

void *xmalloc(size_t bytes) {
  void *p = malloc(bytes ? bytes : 1);
  if (!p) DIE("malloc di %zu byte fallita", bytes);
  return p;
}

void *xcalloc(size_t count, size_t size) {
  void *p = calloc(count ? count : 1, size ? size : 1);
  if (!p) DIE("calloc di %zu x %zu byte fallita", count, size);
  return p;
}

void *xrealloc(void *ptr, size_t bytes) {
  void *p = realloc(ptr, bytes ? bytes : 1);
  if (!p) DIE("realloc di %zu byte fallita", bytes);
  return p;
}

bool array_reserve(void **data, size_t *cap, size_t needed, size_t elem_size) {
  if (needed <= *cap) return true;

  if (elem_size == 0 || needed > SIZE_MAX / elem_size) return false;

  size_t new_cap = *cap ? *cap : 64;

  while (new_cap < needed) {
    if (new_cap > SIZE_MAX / 2) {
      new_cap = needed;
      break;
    }
    new_cap *= 2;
  }

  if (new_cap > SIZE_MAX / elem_size) return false;

  *data = xrealloc(*data, new_cap * elem_size);

  *cap = new_cap;
  return true;
}

void checked_mul_size(size_t a, size_t b, size_t *result) {
  if (result == NULL) DIE("checked_mul_size: puntatore result nullo");

  if (b != 0 && a > SIZE_MAX / b)
    DIE("checked_mul_size: overflow nel prodotto");

  *result = a * b;
}

void reserve_region(size_t *offset, size_t bytes, size_t alignment,
                    size_t *start) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0)
    DIE("reserve_region: allineamento non valido");

  size_t mask = alignment - 1;

  if (offset == NULL || start == NULL) DIE("reserve_region: puntatore nullo");

  if (*offset > SIZE_MAX - mask)
    DIE("reserve_region: overflow durante l'allineamento");

  size_t aligned = (*offset + mask) & ~mask;

  if (bytes > SIZE_MAX - aligned)
    DIE("reserve_region: overflow durante la prenotazione");

  *start = aligned;
  *offset = aligned + bytes;
}