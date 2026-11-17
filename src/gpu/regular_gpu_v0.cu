#include <assert.h>

#include "common.h"
#include "cuda_utils.cuh"
#include "regular.h"
#include "timing.h"
#define ALIGNMENT ((size_t)256)
#define BX 32
#define BY 4

static cudaEvent_t start_evt = NULL;
static cudaEvent_t stop_evt = NULL;
static double gpu_elapsed = 0.0;

static void gpu_timer_start(void) {
  // Inizializza gli eventi la prima volta che vengono usati
  if (!start_evt) {
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));
  }
  gpu_elapsed = 0.0;
}

static double gpu_timer_begin(void) {
  if (!start_evt) {
    CUDA_CHECK(cudaEventCreate(&start_evt));
    CUDA_CHECK(cudaEventCreate(&stop_evt));
  }
  CUDA_CHECK(cudaEventRecord(start_evt, 0));
  return 0.0;
}

static void gpu_timer_accumulate(double t0) {
  (void)t0;

  CUDA_CHECK(cudaEventRecord(stop_evt, 0));
  CUDA_CHECK(cudaEventSynchronize(stop_evt));

  float milliseconds = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_evt, stop_evt));

  gpu_elapsed += (double)milliseconds / 1000.0;
}

static double gpu_timer_end(void) { return gpu_elapsed; }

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

__global__ static void cascade(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const uint8_t *__restrict__ seed_bwd,
    const int *__restrict__ delta,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount);

__device__ void cascade_forward(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const int *__restrict__ delta,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint8_t *__restrict__ supp,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count);

__device__ void cascade_backward(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_bwd,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count);

__global__ static void remove_ij(
    int i,
    int n,
    int Q,
    uint8_t *domain_ij,
    int *domsize_i,
    uint8_t *supp_ij,
    int *outdeg_i,
    int *indeg_ip1,
    uint8_t *seed_fwd,
    uint8_t *seed_bwd,
    const int *deltaT_j,
    int *qcount_ij);
__global__ static void forward_layer(
    int i,
    int Q,
    int m,
    const uint8_t *__restrict__ reach_cur,
    uint8_t *__restrict__ reach_next,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT);
__global__ static void backward_layer(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ can_reach_final_cur,
    const uint8_t *__restrict__ can_reach_final_next,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT);
__global__ static void build_support_graph(
    int n,
    int Q,
    int m,
    uint8_t *supp,
    const uint8_t *__restrict__ reach,
    const uint8_t *__restrict__ can_reach_final,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT,
    int *qcount,
    int *outdeg,
    int *indeg);
__global__ static void apply_filter_domains(
    int n,
    int m,
    uint8_t *domains,
    const int *qcount,
    int *domsize);

static void *gpu_v0_create(const Dfa *dfa, int n) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);

  if (err != cudaSuccess || device_count == 0) {
    return NULL;
  }

  Ctx *c = (Ctx *)xcalloc(1, sizeof(*c));
  int Q = dfa->nstates;
  int m = dfa->nsyms;
  int *delta = dfa->delta;

  if (n <= 0 || m <= 0 || Q <= 0)
    DIE("gpu_v0_create: dimensioni n_vars/dominio/automa incoerenti");

  int device;
  cudaDeviceProp prop;

  CUDA_CHECK(cudaGetDevice(&device));

  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  if (n > prop.maxGridSize[2]) {
    DIE("gpu_v0_create: Il numero di variabili supera la capacità della GPU");
  }

  size_t shared_bytes = 2 * (size_t)Q * sizeof(uint32_t);

  cudaFuncAttributes attr;
  CUDA_CHECK(cudaFuncGetAttributes(&attr, cascade));

  size_t total_shared = shared_bytes + attr.sharedSizeBytes;

  if (total_shared > (size_t)prop.sharedMemPerBlock) {
    if (total_shared > (size_t)prop.sharedMemPerBlockOptin)
      DIE("Shared memory richiesta superiore al limite della GPU");

    CUDA_CHECK(cudaFuncSetAttribute(
        cascade,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)shared_bytes));
  }

  c->dfa = dfa;
  c->n = n;

  size_t *pred_off =
      (size_t *)xcalloc((size_t)Q + 1, sizeof *c->d_predecessors.pred_offset);

  size_t deltaSize = (size_t)m * Q;

  for (size_t i = 0; i < (size_t)Q * m; ++i) {
    int q_dst = delta[i];
    if (q_dst != UNDEF) {
      if (pred_off[q_dst] == SIZE_MAX)
        DIE("overflow nel conteggio predecessori");
      ++pred_off[q_dst];
    }
  }

  size_t sum = 0;
  for (int q = 0; q <= Q; ++q) {
    size_t count = pred_off[q];
    pred_off[q] = sum;
    if (count > SIZE_MAX - sum) DIE("overflow nella prefix-sum");
    sum += count;
  }
  pred_entry_t *pred_ent = (pred_entry_t *)xcalloc(
      pred_off[Q], sizeof *c->d_predecessors.pred_entries);

  size_t *cur = (size_t *)xcalloc(Q, sizeof *cur);
  // cur[q] indica la prossima posizione libera della lista dello stato q.
  for (int q = 0; q < Q; ++q) cur[q] = pred_off[q];
  /*Percorrendo j nel ciclo esterno e k in quello interno, le voci di ogni
   * stato risultano ordinate per j·Q + k, cioè per posizione nella riga di
   * supp*/
  for (int j = 0; j < m; ++j) {
    for (int k = 0; k < Q; ++k) {
      int q_dst = DFA_NEXT(dfa, k, j);
      if (q_dst != UNDEF) {
        size_t pos = cur[q_dst]++;
        pred_ent[pos] = make_uint2((uint32_t)j, (uint32_t)k);
      }
    }
  }
  for (int q = 0; q < Q; ++q) {
    assert(cur[q] == pred_off[q + 1]);
  }
  free(cur);

  size_t sz_supp;
  size_t sz_qcount, sz_outdeg, sz_indeg;
  size_t off_supp, off_qcount, off_outdeg;
  size_t off_indeg;
  size_t sz_offset, sz_entries;
  size_t off_offset, off_entries;
  size_t sz_deltaT, sz_domsize;
  size_t off_deltaT, off_domsize;
  size_t sz_delta, off_delta;
  size_t sz_is_final, sz_domains;
  size_t off_is_final, off_domains;
  size_t call_bytes = 2 * (size_t)Q;
  size_t off_call;
  size_t offset = 0;

  size_t rows = (size_t)n + 1;
  size_t nm, nQ, rowsQ;

  /* Dimensioni degli array */
  checked_mul_size(rows, (size_t)Q, &rowsQ);
  checked_mul_size((size_t)n, (size_t)m, &nm);
  checked_mul_size((size_t)n, (size_t)Q, &nQ);
  checked_mul_size(nm, (size_t)Q, &sz_supp);
  checked_mul_size(nm, sizeof(int), &sz_qcount);
  checked_mul_size(nQ, sizeof(int), &sz_outdeg);
  checked_mul_size(rowsQ, sizeof(int), &sz_indeg);
  checked_mul_size(deltaSize, sizeof(int), &sz_deltaT);
  checked_mul_size(deltaSize, sizeof(int), &sz_delta);
  checked_mul_size((size_t)n, sizeof(*c->d_domsize), &sz_domsize);
  checked_mul_size((size_t)Q, sizeof(*c->d_is_final), &sz_is_final);
  checked_mul_size(nm, sizeof(*c->d_domains), &sz_domains);
  checked_mul_size((size_t)Q + 1, sizeof(size_t), &sz_offset);
  checked_mul_size(pred_off[Q], sizeof(pred_entry_t), &sz_entries);

  /* Costruzione del layout */
  reserve_region(&offset, sz_supp, ALIGNMENT, &off_supp);
  reserve_region(&offset, sz_qcount, ALIGNMENT, &off_qcount);
  reserve_region(&offset, sz_outdeg, ALIGNMENT, &off_outdeg);
  reserve_region(&offset, sz_indeg, ALIGNMENT, &off_indeg);
  reserve_region(&offset, sz_domsize, ALIGNMENT, &off_domsize);
  reserve_region(&offset, sz_offset, ALIGNMENT, &off_offset);
  reserve_region(&offset, sz_entries, ALIGNMENT, &off_entries);
  reserve_region(&offset, sz_deltaT, ALIGNMENT, &off_deltaT);
  reserve_region(&offset, sz_deltaT, ALIGNMENT, &off_delta);
  reserve_region(&offset, sz_is_final, ALIGNMENT, &off_is_final);
  reserve_region(&offset, sz_domains, ALIGNMENT, &off_domains);
  reserve_region(&offset, call_bytes, ALIGNMENT, &off_call);

  CUDA_CHECK(cudaMalloc(&c->d_memory, offset));
  CUDA_CHECK(cudaMemset(c->d_memory, 0x00, offset));

  char *base = (char *)c->d_memory;

  c->d_supp = (uint8_t *)(base + off_supp);
  c->d_qcount = (int *)(base + off_qcount);
  c->d_outdeg = (int *)(base + off_outdeg);
  c->d_indeg = (int *)(base + off_indeg);
  c->d_domsize = (int *)(base + off_domsize);
  c->d_seed_fwd = (uint8_t *)(base + off_call);
  c->d_seed_bwd = c->d_seed_fwd + Q;
  c->call_bytes = call_bytes;
  c->d_predecessors.pred_offset = (size_t *)(base + off_offset);
  c->d_predecessors.pred_entries = (pred_entry_t *)(base + off_entries);
  c->d_deltaT = (const int *)(base + off_deltaT);
  c->d_delta = (const int *)(base + off_delta);
  c->d_is_final = (const uint8_t *)(base + off_is_final);
  c->d_domains = (uint8_t *)(base + off_domains);

  size_t *d_predecessors_pred_offset_temp = (size_t *)(base + off_offset);
  CUDA_CHECK(cudaMemcpy(
      d_predecessors_pred_offset_temp,
      pred_off,
      sz_offset,
      cudaMemcpyHostToDevice));
  pred_entry_t *d_predecessors_pred_entries_temp =
      (pred_entry_t *)(base + off_entries);
  CUDA_CHECK(cudaMemcpy(
      d_predecessors_pred_entries_temp,
      pred_ent,
      sz_entries,
      cudaMemcpyHostToDevice));

  free(pred_ent);
  free(pred_off);

  int *deltaT = (int *)xmalloc(sz_deltaT);
  for (int j = 0; j < m; ++j) {
    for (int k = 0; k < Q; ++k) {
      deltaT[(size_t)j * Q + k] = delta[(size_t)k * m + j];
    }
  }

  int *d_deltaT_temp = (int *)(base + off_deltaT);
  CUDA_CHECK(
      cudaMemcpy(d_deltaT_temp, deltaT, sz_deltaT, cudaMemcpyHostToDevice));
  free(deltaT);

  int *d_delta_temp = (int *)(base + off_delta);
  CUDA_CHECK(cudaMemcpy(d_delta_temp, delta, sz_delta, cudaMemcpyHostToDevice));

  uint8_t *d_is_final_temp = (uint8_t *)(base + off_is_final);
  CUDA_CHECK(cudaMemcpy(
      d_is_final_temp, dfa->is_final, sz_is_final, cudaMemcpyHostToDevice));

  c->h_domsize = (int *)xmalloc(sz_domsize);

  return c;
}

static void gpu_v0_destroy(void *p) {
  Ctx *c = (Ctx *)p;
  if (c == NULL) return;

  CUDA_CHECK(cudaFree(c->d_memory));
  free(c->h_domsize);
  free(c);
  return;
}

static RegStatus gpu_v0_filter(void *p, Domains *dom) {
  Ctx *c = (Ctx *)p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("inc_filter: dimensioni dominio/automa incoerenti");
  CUDA_CHECK(
      cudaMemcpy(c->d_domains, dom->d, (size_t)n * m, cudaMemcpyHostToDevice));
  void *d_block_memory;
  uint8_t *d_can_reach_final; /* nodes da cui si arriva ad uno stato finale*/
  uint8_t *d_reach;           /* N_1 ... N_n+1 */

  size_t off_can_reach_final;
  size_t off_reach;
  size_t offset = 0;
  if ((size_t)n == SIZE_MAX) DIE("overflow nel calcolo di n + 1");
  size_t sz_layers;
  checked_mul_size((size_t)n + 1, (size_t)Q, &sz_layers);

  reserve_region(&offset, sz_layers, ALIGNMENT, &off_can_reach_final);
  reserve_region(&offset, sz_layers, ALIGNMENT, &off_reach);

  gpu_timer_begin();
  CUDA_CHECK(cudaMalloc(&d_block_memory, offset));
  CUDA_CHECK(cudaMemset(d_block_memory, 0x00, offset));

  char *base = (char *)d_block_memory;
  d_can_reach_final = (uint8_t *)(base + off_can_reach_final);
  d_reach = (uint8_t *)(base + off_reach);

  CUDA_CHECK(cudaMemset(d_reach + M->q0, 1, sizeof(uint8_t)));
  CUDA_CHECK(cudaMemcpy(
      d_can_reach_final + ((size_t)n * Q),
      c->d_is_final,
      (size_t)Q,
      cudaMemcpyDeviceToDevice));

  cudaStream_t stream_forward;
  cudaStream_t stream_backward;
  cudaStream_t stream_build;

  CUDA_CHECK(cudaStreamCreate(&stream_forward));
  CUDA_CHECK(cudaStreamCreate(&stream_backward));
  CUDA_CHECK(cudaStreamCreate(&stream_build));

  dim3 block(BX, BY, 1);
  dim3 grid_2d((Q + BX - 1) / BX, (m + BY - 1) / BY, 1);
  dim3 grid_3d((Q + BX - 1) / BX, (m + BY - 1) / BY, n);

  for (int i = 0; i < n; ++i) {
    const uint8_t *reach_cur = d_reach + (size_t)i * Q;
    uint8_t *reach_next = d_reach + (size_t)(i + 1) * Q;
    forward_layer<<<grid_2d, block, 0, stream_forward>>>(
        i, Q, m, reach_cur, reach_next, c->d_domains, c->d_deltaT);
  }

  for (int i = n - 1; i >= 0; --i) {
    uint8_t *can_reach_final_cur = d_can_reach_final + (size_t)i * Q;
    const uint8_t *can_reach_final_next =
        d_can_reach_final + (size_t)(i + 1) * Q;
    backward_layer<<<grid_2d, block, 0, stream_backward>>>(
        i,
        Q,
        m,
        can_reach_final_cur,
        can_reach_final_next,
        c->d_domains,
        c->d_deltaT);
  }

  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaStreamSynchronize(stream_forward));
  CUDA_CHECK(cudaStreamSynchronize(stream_backward));

  build_support_graph<<<grid_3d, block, 0, stream_build>>>(
      n,
      Q,
      m,
      c->d_supp,
      d_reach,
      d_can_reach_final,
      c->d_domains,
      c->d_deltaT,
      c->d_qcount,
      c->d_outdeg,
      c->d_indeg);
  CUDA_CHECK(cudaGetLastError());

  dim3 grid_dom((m + BX - 1) / BX, (n + BY - 1) / BY, 1);
  apply_filter_domains<<<grid_dom, block, 0, stream_build>>>(
      n, m, c->d_domains, c->d_qcount, c->d_domsize);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaStreamSynchronize(stream_build));
  CUDA_CHECK(
      cudaMemcpy(dom->d, c->d_domains, (size_t)n * m, cudaMemcpyDeviceToHost));

  gpu_timer_accumulate(0);
  CUDA_CHECK(cudaFree(d_block_memory));

  CUDA_CHECK(cudaStreamDestroy(stream_forward));
  CUDA_CHECK(cudaStreamDestroy(stream_backward));
  CUDA_CHECK(cudaStreamDestroy(stream_build));

  int empty_domains = count_empty_domains(c);
  return empty_domains > 0 ? REG_FAIL : REG_OK;
}

static RegStatus gpu_v0_remove_value(void *p, Domains *dom, int i, int j) {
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

  size_t shared_bytes = 2 * (size_t)Q * sizeof(uint32_t);
  cascade<<<2, threads, shared_bytes>>>(
      i,
      Q,
      m,
      n,
      c->d_domains,
      c->d_domsize,
      c->d_seed_fwd,
      c->d_seed_bwd,
      c->d_delta,
      c->d_predecessors.pred_offset,
      c->d_predecessors.pred_entries,
      c->d_supp,
      c->d_outdeg,
      c->d_indeg,
      c->d_qcount);

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(
      cudaMemcpy(dom->d, c->d_domains, (size_t)n * m, cudaMemcpyDeviceToHost));

  gpu_timer_accumulate(0);
  int empty_domains = count_empty_domains(c);
  return empty_domains > 0 ? REG_FAIL : REG_OK;
}

__global__ static void cascade(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const uint8_t *__restrict__ seed_bwd,
    const int *__restrict__ delta,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount) {
  extern __shared__ uint32_t frontiers[];
  __shared__ int current_count;
  __shared__ int next_count;

  int tid = threadIdx.x;

  if (tid == 0) {
    current_count = 0;
    next_count = 0;
  }
  __syncthreads();

  if (blockIdx.x == 0) {
    cascade_backward(
        i,
        Q,
        m,
        domains,
        domains_size,
        seed_bwd,
        pred_offset,
        pred_entries,
        supp,
        outdeg,
        indeg,
        qcount,
        frontiers,
        &current_count,
        &next_count);
  }

  if (blockIdx.x == 1) {
    cascade_forward(
        i,
        Q,
        m,
        n,
        domains,
        domains_size,
        seed_fwd,
        delta,
        outdeg,
        indeg,
        qcount,
        supp,
        frontiers,
        &current_count,
        &next_count);
  }
}

__device__ __forceinline__ int
warp_aggregated_reserve(int *counter, bool predicate, int lane) {
  const unsigned FULL_MASK = 0xffffffffu;

  unsigned mask = __ballot_sync(FULL_MASK, predicate);

  if (mask == 0) return -1;

  int leader = __ffs(mask) - 1;

  int count = __popc(mask);

  int base = 0;

  if (lane == leader) base = atomicAdd(counter, count);

  base = __shfl_sync(FULL_MASK, base, leader);

  unsigned lower_mask = (1u << lane) - 1u;
  int rank = __popc(mask & lower_mask);

  return base + rank;
}

__device__ void cascade_forward(
    int i,
    int Q,
    int m,
    int n,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_fwd,
    const int *__restrict__ delta,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint8_t *__restrict__ supp,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count) {
  int layer = i + 1;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + Q;
  uint8_t current_frontiers = 0;

  int tid_local = threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int num_warps = blockDim.x / 32;

  __syncthreads();

  for (int qbase = 0; qbase < Q; qbase += blockDim.x) {
    int q = qbase + tid_local;

    bool predicate = (q < Q && seed_fwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    if (predicate) {
      frontier[current_frontiers][pos] = (uint32_t)q;
    }
  }

  __syncthreads();

  while (*current_count > 0 && layer < n) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontiers][p];

      for (int jbase = 0; jbase < m; jbase += 32) {
        int j = jbase + lane;
        bool inserted = false;
        bool removed = false;
        uint32_t q_to_insert = 0;
        if (j < m) {
          int q_dst = delta[(size_t)q * m + j];

          if (q_dst < 0 || q_dst >= Q) continue;

          size_t supp_idx = ((size_t)layer * m + j) * Q + q;

          if (supp[supp_idx]) {
            supp[supp_idx] = 0;
            removed = true;

            unsigned removed_mask = __ballot_sync(0xffffffffu, removed);

            int removed_count = __popc(removed_mask);

            if (removed_count > 0) {
              int leader = __ffs(removed_mask) - 1;

              if (lane == leader) {
                atomicSub(&outdeg[(size_t)layer * Q + q], removed_count);
              }
            }

            int old_indeg =
                atomicSub(&indeg[(size_t)(layer + 1) * Q + q_dst], 1);
            int old_qcount = atomicSub(&qcount[(size_t)layer * m + j], 1);

            if (old_indeg == 1 && layer + 1 < n) {
              inserted = true;
              q_to_insert = (uint32_t)q_dst;
            }

            if (old_qcount == 1) {
              domains[(size_t)layer * m + j] = 0;
              atomicSub(&domains_size[layer], 1);
            }
          }
        }
        int pos = warp_aggregated_reserve((int *)next_count, inserted, lane);

        if (inserted) {
          frontier[1 - current_frontiers][pos] = q_to_insert;
        }
      }
    }
    __syncthreads();
    ++layer;
    current_frontiers = 1 - current_frontiers;

    if (tid_local == 0) {
      *current_count = *next_count;
      *next_count = 0;
    }
    __syncthreads();
  }
}

__device__ void cascade_backward(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ domains,
    int *__restrict__ domains_size,
    const uint8_t *__restrict__ seed_bwd,
    const size_t *__restrict__ pred_offset,
    const uint2 *__restrict__ pred_entries,
    uint8_t *__restrict__ supp,
    int *__restrict__ outdeg,
    int *__restrict__ indeg,
    int *__restrict__ qcount,
    uint32_t *__restrict__ frontiers,
    volatile int *__restrict__ current_count,
    volatile int *__restrict__ next_count) {
  int layer = i;
  uint32_t *frontier[2];
  frontier[0] = frontiers;
  frontier[1] = frontiers + Q;
  uint8_t current_frontiers = 0;

  int tid_local = threadIdx.x;
  int lane = threadIdx.x % 32;
  int warp = threadIdx.x / 32;
  int num_warps = blockDim.x / 32;

  __syncthreads();

  for (int qbase = 0; qbase < Q; qbase += blockDim.x) {
    int q = qbase + tid_local;

    bool predicate = (q < Q && seed_bwd[q] != 0);

    int pos = warp_aggregated_reserve((int *)current_count, predicate, lane);

    if (predicate) {
      frontier[current_frontiers][pos] = (uint32_t)q;
    }
  }

  __syncthreads();

  while (*current_count > 0 && layer > 0) {
    for (int p = warp; p < *current_count; p += num_warps) {
      uint32_t q = frontier[current_frontiers][p];
      size_t begin = __ldg(&pred_offset[q]);
      size_t end = __ldg(&pred_offset[q + 1]);

      for (size_t pred_q = begin + lane; pred_q < end; pred_q += 32) {
        uint2 entry = __ldg(&pred_entries[pred_q]);

        uint32_t j = entry.x;
        uint32_t k = entry.y;
        size_t supp_idx = ((size_t)(layer - 1) * m + j) * Q + k;

        if (supp[supp_idx]) {
          supp[supp_idx] = 0;

          atomicSub(&indeg[(size_t)layer * Q + q], 1);

          int old_outdeg = atomicSub(&outdeg[(size_t)(layer - 1) * Q + k], 1);

          if (old_outdeg == 1) {
            int pos = atomicAdd((int *)next_count, 1);

            if (pos < Q) {
              frontier[1 - current_frontiers][pos] = k;
            }
          }
          int old_qcount = atomicSub(&qcount[(size_t)(layer - 1) * m + j], 1);

          if (old_qcount == 1) {
            domains[(size_t)(layer - 1) * m + j] = 0;
            atomicSub(&domains_size[layer - 1], 1);
          }
        }
      }
    }

    __syncthreads();

    --layer;
    current_frontiers = 1 - current_frontiers;

    if (tid_local == 0) {
      *current_count = *next_count;
      *next_count = 0;
    }
    __syncthreads();
  }
}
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
    int *__restrict__ qcount_ij) {
  int tid = threadIdx.x;
  int stride = blockDim.x;

  if (tid == 0 && *domain_ij) {
    *domain_ij = 0;
    --(*domsize_i);
    *qcount_ij = 0;
  }

  for (int k = tid; k < Q; k += stride) {
    if (supp_ij[k]) {
      supp_ij[k] = 0;

      int out = --outdeg_i[k];

      if (out == 0 && i > 0) seed_bwd[k] = 1;

      int q_dst = deltaT_j[k];
      assert(q_dst != UNDEF);

      int old_in = atomicSub(&indeg_ip1[q_dst], 1);

      if (old_in == 1 && i + 1 < n) seed_fwd[q_dst] = 1;
    }
  }
}

__global__ static void forward_layer(
    int i,
    int Q,
    int m,
    const uint8_t *__restrict__ reach_cur,
    uint8_t *__restrict__ reach_next,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;

  if (k >= Q || j >= m) return;

  int q_dst = deltaT[(size_t)j * Q + k];
  if (reach_cur[k] && domains[(size_t)i * m + j] && q_dst != UNDEF) {
    reach_next[q_dst] = 1;
  }
}

__global__ static void backward_layer(
    int i,
    int Q,
    int m,
    uint8_t *__restrict__ can_reach_final_cur,
    const uint8_t *__restrict__ can_reach_final_next,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;

  if (k >= Q || j >= m) return;

  int q_dst = deltaT[(size_t)j * Q + k];
  if (q_dst != UNDEF && domains[(size_t)i * m + j] &&
      can_reach_final_next[q_dst]) {
    can_reach_final_cur[k] = 1;
  }
}

__global__ static void build_support_graph(
    int n,
    int Q,
    int m,
    uint8_t *__restrict__ supp,
    const uint8_t *__restrict__ reach,
    const uint8_t *__restrict__ can_reach_final,
    const uint8_t *__restrict__ domains,
    const int *__restrict__ deltaT,
    int *__restrict__ qcount,
    int *__restrict__ outdeg,
    int *__restrict__ indeg) {
  int i = blockIdx.z;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  bool valid = false;

  if (j < m && k < Q) {
    int q_dst = deltaT[(size_t)j * Q + k];

    if (q_dst != UNDEF && q_dst < Q && domains[(size_t)i * m + j] &&
        can_reach_final[(size_t)(i + 1) * Q + q_dst] &&
        reach[(size_t)i * Q + k]) {
      valid = true;

      supp[((size_t)i * m + j) * Q + k] = 1;

      atomicAdd(&outdeg[(size_t)i * Q + k], 1);
      atomicAdd(&indeg[(size_t)(i + 1) * Q + q_dst], 1);
    }
  }
  unsigned int mask = __ballot_sync(0xffffffff, valid);
  int count = __popc(mask);

  int lane_id = threadIdx.x & 31;

  if (lane_id == 0 && count > 0) atomicAdd(&qcount[(size_t)i * m + j], count);
}

__global__ static void apply_filter_domains(
    int n,
    int m,
    uint8_t *__restrict__ domains,
    const int *__restrict__ qcount,
    int *__restrict__ domsize) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;

  bool supported = false;

  if (i < n && j < m) {
    size_t idx = (size_t)i * m + j;

    supported = (domains[idx] && qcount[idx] > 0);

    domains[idx] = (uint8_t)supported;
  }

  unsigned int mask = __ballot_sync(0xffffffff, supported);
  int count = __popc(mask);

  if ((threadIdx.x & 31) == 0 && i < n && count > 0) {
    atomicAdd(&domsize[i], count);
  }
}

extern "C" const RegularImpl regular_gpu_v0 = {
    "regular_gpu_v0",
    gpu_v0_create,
    gpu_v0_filter,
    gpu_v0_remove_value,
    gpu_v0_destroy,
    gpu_timer_start,
    gpu_timer_end,
};
