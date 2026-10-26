#include "domains.h"

#include <string.h>

Domains *domains_create(int n, int m) {
  if (n <= 0 || m <= 0) DIE("domains_create: dimensioni non valide");
  Domains *D = xmalloc(sizeof *D);
  D->n = n;
  D->m = m;
  D->d = xmalloc((size_t)n * m);
  memset(D->d, 0x01, (size_t)n * m);
  return D;
}

void domains_free(Domains *D) {
  if (!D) return;
  free(D->d);
  free(D);
}

Domains *domains_clone(const Domains *D) {
  Domains *C = domains_create(D->n, D->m);
  memcpy(C->d, D->d, (size_t)D->n * D->m);
  return C;
}

void domains_copy(Domains *dst, const Domains *src) {
  if (dst->n != src->n || dst->m != src->m)
    DIE("domains_copy: dimensioni diverse");
  memcpy(dst->d, src->d, (size_t)src->n * src->m);
}

int domains_equal(const Domains *A, const Domains *B) {
  return A->n == B->n && A->m == B->m &&
         memcmp(A->d, B->d, (size_t)A->n * A->m) == 0;
}

long domains_size(const Domains *D) {
  long c = 0;
  for (size_t x = 0; x < (size_t)D->n * D->m; x++) c += D->d[x];
  return c;
}

int domains_has_empty(const Domains *D) {
  for (int i = 0; i < D->n; i++) {
    int any = 0;
    for (int j = 0; j < D->m && !any; j++) any = DOM(D, i, j);
    if (!any) return 1;
  }
  return 0;
}

void domains_randomize(Domains *D, Rng *rng, double p_keep) {
  for (int i = 0; i < D->n; i++) {
    int any = 0;
    for (int j = 0; j < D->m; j++) {
      DOM(D, i, j) = (rng_double(rng) < p_keep);
      any |= DOM(D, i, j);
    }
    if (!any) DOM(D, i, rng_int(rng, D->m)) = 1;
  }
}
