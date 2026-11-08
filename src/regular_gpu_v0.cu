#include "common.h"
#include "cuda_utils.cuh"
#include "regular.h"

typedef struct {
  int *d_deltaT;       /* nstates*nsyms */
  uint8_t *d_is_final; /* nstates, 0/1 */
  // uint8_t *d_B;           /* arcs da cui si arriva ad uno stato finale*/
  // uint8_t *d_reach;       /* N_1 ... N_n+1 */
  uint8_t *d_supp;        /* Q_ij paper*/
  int *d_qcount;          /*n arcs in Q_ij */
  int *d_outdeg;          /* arcs uscenti (i,k) */
  int *d_indeg;           /* arcs entranti in (i,k)  */
  int *d_domsize;         /* numero di valori presenti in dom[i] */
  size_t d_empty_domains; /* numero di domini vuoti */
  uint8_t *h_domains;
  uint8_t *d_domains;
} Ctx;

#define ALIGNMENT 256

static bool reserve_region(size_t *offset, size_t bytes, size_t *start) {
  /* Arrotonda offset al multiplo successivo di 256 */
  if (*offset > SIZE_MAX - (ALIGNMENT - 1)) return false;

  size_t aligned = (*offset + ALIGNMENT - 1) & ~((size_t)ALIGNMENT - 1);

  if (bytes > SIZE_MAX - aligned) return false;

  *start = aligned;
  *offset = aligned + bytes;

  return true;
}

static void *gpu_v0_create(const Dfa *dfa, int n) {
  Ctx *c = (Ctx *)xmalloc(sizeof(*c));
  int Q = dfa->nstates;
  int m = dfa->nsyms;
  if (n < 0 || m <= 0 || Q <= 0)
    DIE("gpu_v0_create: dimensioni n_vars/dominio/automa incoerenti");

  size_t sz_supp;
  size_t sz_qcount, sz_outdeg, sz_indeg;
  size_t off_supp, off_qcount, off_outdeg;
  size_t off_indeg, off_domsize;
  size_t offset = 0;

  size_t rows = (size_t)n + 1;
  size_t nm, nQ, rowsQ;

  /* Dimensioni degli array */
  if (!checked_mul(rows, (size_t)Q, &rowsQ) ||
      !checked_mul((size_t)n, (size_t)m, &nm) ||
      !checked_mul((size_t)n, (size_t)Q, &nQ) ||
      !checked_mul(nm, (size_t)Q, &sz_supp) ||
      !checked_mul(nm, sizeof(int), &sz_qcount) ||
      !checked_mul(nQ, sizeof(int), &sz_outdeg) ||
      !checked_mul(rowsQ, sizeof(int), &sz_indeg))
    DIE("gpu_v0_create: dimensione di qualche vettore del context incoerente");

  /* Costruzione del layout */
  if (!reserve_region(&offset, sz_supp, &off_supp) ||
      !reserve_region(&offset, sz_qcount, &off_qcount) ||
      !reserve_region(&offset, sz_outdeg, &off_outdeg) ||
      !reserve_region(&offset, sz_indeg, &off_indeg) ||
      !reserve_region(&offset, n, &off_domsize))
    DIE("gpu_v0_create: impossibile riservare l'indirizzo base + offset a "
        "qualche array del context");

  void *d_memory = NULL;
  CUDA_CHECK(cudaMalloc(&d_memory, offset));

  char *base = (char *)d_memory;

  c->d_supp = (uint8_t *)(base + off_supp);
  c->d_qcount = (int *)(base + off_qcount);
  c->d_outdeg = (int *)(base + off_outdeg);
  c->d_indeg = (int *)(base + off_indeg);
  c->d_domsize = (int *)(base + off_domsize);

  return c;
}

static void gpu_v0_destroy(void *p) { return; }
static RegStatus gpu_v0_filter(void *p, Domains *dom) {}