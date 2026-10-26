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
