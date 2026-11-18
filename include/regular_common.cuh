
#ifndef REGULAR_GPU_V0_H
#define REGULAR_GPU_V0_H
#include "cuda_utils.cuh"
#include "regular.h"

typedef uint2 pred_entry_t;

typedef struct {
  const size_t *pred_offset;
  const pred_entry_t *pred_entries;
} Predecessors;

typedef struct {
  const Dfa *dfa;
  int n;
  const int *d_deltaT; /* nstates*nsyms */
  const int *d_delta;
  const uint8_t *d_is_final; /* nstates, 0/1 */
  uint8_t *d_supp;           /* Q_ij paper*/
  int *d_qcount;             /*n arcs in Q_ij */
  int *d_outdeg;             /* arcs uscenti (i,k) */
  int *d_indeg;              /* arcs entranti in (i,k)  */
  int *d_domsize;            /* numero di valori presenti in dom[i] */
  int *h_domsize;
  uint8_t *d_seed_fwd;
  uint8_t *d_seed_bwd;
  size_t call_bytes;
  Predecessors d_predecessors;
  uint8_t *d_domains;
  void *d_memory;
} Ctx;

void *gpu_v0_create(const Dfa *dfa, int n);
void gpu_v0_destroy(void *p);
RegStatus gpu_v0_filter(void *p, Domains *dom);

__global__ static void remove_ij(
    int i,
    int n,
    int Q,
    uint8_t *__restrict__ domain_ij,
    int *__restrict__ domsize_i,
    uint8_t *__restrict__ supp_ij,
    int *__restrict__ outdeg_i,
    int *__restrict__ indeg_ip1,
    uint8_t *__restrict__ seed_fwd,
    uint8_t *__restrict__ seed_bwd,
    const int *__restrict__ deltaT_j,
    int *__restrict__ qcount_ij);

static int count_empty_domains(Ctx *c) {
  const int n = c->n;
  size_t sz_domsize = (size_t)n * sizeof(*c->d_domsize);

  CUDA_CHECK(cudaMemcpy(
      c->h_domsize, c->d_domsize, sz_domsize, cudaMemcpyDeviceToHost));

  int empty_domains = 0;

  for (int i = 0; i < n; ++i) {
    if (c->h_domsize[i] == 0) ++empty_domains;
  }

  return empty_domains;
}

template <typename CascadePolicy>
static RegStatus gpu_remove_value_generic(void *p, Domains *dom, int i, int j) {
  Ctx *c = (Ctx *)p;
  const Dfa *M = c->dfa;
  if (dom->n != c->n || dom->m != c->dfa->nsyms)
    DIE("gpu_v0_filter: dimensioni dominio/automa incoerenti");
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (i < 0 || i >= n || j < 0 || j >= m)
    DIE("gpu_v0_remove_value: indici fuori dai limiti");

  // set zero to both seed_fwd and seed_bwd
  gpu_timer_begin();
  CUDA_CHECK(cudaMemset(c->d_seed_fwd, 0x00, c->call_bytes));
  size_t ij = (size_t)i * m + j;

  uint8_t *d_domain_ij = c->d_domains + ij;
  uint8_t *d_supp_ij = c->d_supp + ij * Q;

  int *d_outdeg_i = c->d_outdeg + (size_t)i * Q;
  int *d_indeg_ip1 = c->d_indeg + (size_t)(i + 1) * Q;

  const int *d_deltaT_j = c->d_deltaT + (size_t)j * Q;

  int *d_domsize_i = c->d_domsize + i;
  int *d_qcount_ij = c->d_qcount + ij;

  const int threads = 256;
  remove_ij<<<1, threads>>>(
      i,
      n,
      Q,
      d_domain_ij,
      d_domsize_i,
      d_supp_ij,
      d_outdeg_i,
      d_indeg_ip1,
      c->d_seed_fwd,
      c->d_seed_bwd,
      d_deltaT_j,
      d_qcount_ij);

  CUDA_CHECK(cudaGetLastError());

  // --- PUNTO DI VARIAZIONE INCAPSULATO NELLA POLICY ---
  CascadePolicy::launch(i, Q, m, n, c, threads);
  // ----------------------------------------------------

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(
      cudaMemcpy(dom->d, c->d_domains, (size_t)n * m, cudaMemcpyDeviceToHost));

  gpu_timer_accumulate(0);
  int empty_domains = count_empty_domains(c);
  return empty_domains > 0 ? REG_FAIL : REG_OK;
}

#endif
