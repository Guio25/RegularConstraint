
#ifndef REGULAR_GPU_V0_H
#define REGULAR_GPU_V0_H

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

#ifdef __CUDACC__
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
#endif

#endif