#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "regular.h"
#include "stateset.h"
#include "timing.h"

#define CPU_ALIGNMENT ((size_t)_Alignof(max_align_t))

typedef struct Arc Arc;
typedef size_t ArcId;

struct Arc {
  int vj;
  int q_src;
  ArcId out_prev, out_next;
  ArcId in_prev, in_next;
  ArcId qij_prev, qij_next;
};

typedef struct {
  ArcId head;
  size_t len;
} ArcList;

typedef struct {
  const Dfa *dfa;
  int n;
  int *domsize;         /* numero di valori presenti in dom[i] */
  size_t empty_domains; /* numero di domini vuoti */
  Arc *arcs;
  size_t narcs;
  size_t cap_arcs;

  ArcList *Q_ij;    /* n*m (dove m = dfa->nsyms)*/
  ArcList *inarcs;  /* n+1*|Q| (dove |Q| = dfa->nstates) */
  ArcList *outarcs; /* n*|Q| */
  void *cpu_memory;
} Ctx;

static void decrement_outdeg(void *p, Domains *dom, int i, int qk);
static void decrement_indeg(void *p, Domains *dom, int i, int qk);

#define ARC_LIST_INSERT_IMPL(c, list, a, id, prev_field, next_field)  \
  do {                                                                \
    (a)->prev_field = 0;                                              \
    (a)->next_field = (list)->head;                                   \
    if ((list)->head != 0) (c)->arcs[(list)->head].prev_field = (id); \
    (list)->head = (id);                                              \
    (list)->len++;                                                    \
  } while (0)

static void qij_insert(Ctx *c, ArcList *list, Arc *a, ArcId id) {
  ARC_LIST_INSERT_IMPL(c, list, a, id, qij_prev, qij_next);
}

static void inarc_insert(Ctx *c, ArcList *list, Arc *a, ArcId id) {
  ARC_LIST_INSERT_IMPL(c, list, a, id, in_prev, in_next);
}

static void outarc_insert(Ctx *c, ArcList *list, Arc *a, ArcId id) {
  ARC_LIST_INSERT_IMPL(c, list, a, id, out_prev, out_next);
}

#define ARC_LIST_REMOVE_IMPL(c, list, a, prev_field, next_field) \
  do {                                                           \
    ArcId prev = (a)->prev_field;                                \
    ArcId next = (a)->next_field;                                \
                                                                 \
    if (prev != 0)                                               \
      (c)->arcs[prev].next_field = next;                         \
    else                                                         \
      (list)->head = next;                                       \
                                                                 \
    if (next != 0) (c)->arcs[next].prev_field = prev;            \
                                                                 \
    (a)->prev_field = 0;                                         \
    (a)->next_field = 0;                                         \
    (list)->len--;                                               \
  } while (0)

static void qij_remove(Ctx *c, ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(c, list, a, qij_prev, qij_next);
}

static void inarc_remove(Ctx *c, ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(c, list, a, in_prev, in_next);
}

static void outarc_remove(Ctx *c, ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(c, list, a, out_prev, out_next);
}

static bool remove_dom_value(Ctx *c, Domains *dom, int i, int j) {
  if (!DOM(dom, i, j)) return false;

  DOM(dom, i, j) = 0;

  assert(c->domsize[i] > 0);
  --c->domsize[i];

  if (c->domsize[i] == 0) ++c->empty_domains;

  return true;
}

static void next_generation(unsigned int *mark, const int Q,
                            unsigned int *generation) {
  if (*generation == UINT_MAX) {
    memset(mark, 0, Q * sizeof *mark);
    *generation = 1;
  } else {
    ++(*generation);
  }
}

static bool arc_reserve(Ctx *c, size_t needed) {
  void *data = c->arcs;
  if (!array_reserve(&data, &c->cap_arcs, needed, sizeof *c->arcs))
    return false;
  c->arcs = data;
  return true;
}

static bool arc_alloc(Ctx *c, ArcId *result) {
  if (c->narcs > SIZE_MAX - 2) return false;

  if (!arc_reserve(c, c->narcs + 2)) return false;

  ArcId id = ++c->narcs;

  memset(&c->arcs[id], 0, sizeof(Arc));

  *result = id;
  return true;
}

static void *inc_create(const Dfa *dfa, int n) {
  const int Q = dfa->nstates;
  const int m = dfa->nsyms;

  Ctx *c = xcalloc(1, sizeof(*c));

  c->dfa = dfa;
  c->n = n;

  c->arcs = NULL;
  c->narcs = 0;
  c->cap_arcs = 0;

  c->empty_domains = 0;

  size_t nQ;
  size_t nm;
  size_t nplus1Q;

  if ((size_t)n == SIZE_MAX) DIE("overflow nel calcolo di n + 1");

  if (!checked_mul_size((size_t)n, (size_t)Q, &nQ) ||
      !checked_mul_size((size_t)n, (size_t)m, &nm) ||
      !checked_mul_size((size_t)n + 1, (size_t)Q, &nplus1Q))
    DIE("overflow nel calcolo delle dimensioni degli array");

  /*
   * Calcolo della dimensione in byte di ciascuna regione.
   */
  size_t sz_domsize;
  size_t sz_Qij;
  size_t sz_inarcs;
  size_t sz_outarcs;

  if (!checked_mul_size(n, sizeof(*c->domsize), &sz_domsize) ||
      !checked_mul_size(nm, sizeof(*c->Q_ij), &sz_Qij) ||
      !checked_mul_size(nplus1Q, sizeof(*c->inarcs), &sz_inarcs) ||
      !checked_mul_size(nQ, sizeof(*c->outarcs), &sz_outarcs))
    DIE("overflow nel calcolo delle dimensioni in byte");

  /*
   * Costruzione del layout della memoria.
   */
  size_t offset = 0;

  size_t off_domsize;
  size_t off_Qij;
  size_t off_inarcs;
  size_t off_outarcs;

  if (!reserve_region(&offset, sz_domsize, CPU_ALIGNMENT, &off_domsize) ||
      !reserve_region(&offset, sz_Qij, CPU_ALIGNMENT, &off_Qij) ||
      !reserve_region(&offset, sz_inarcs, CPU_ALIGNMENT, &off_inarcs) ||
      !reserve_region(&offset, sz_outarcs, CPU_ALIGNMENT, &off_outarcs))
    DIE("overflow nel layout della memoria CPU");

  c->cpu_memory = xcalloc(1, offset);

  char *base = (char *)c->cpu_memory;

  c->domsize = (int *)(base + off_domsize);
  c->Q_ij = (ArcList *)(base + off_Qij);
  c->inarcs = (ArcList *)(base + off_inarcs);
  c->outarcs = (ArcList *)(base + off_outarcs);

  return c;
}

static void inc_destroy(void *p) {
  Ctx *c = p;
  if (c == NULL) return;

  free(c->arcs);
  free(c->cpu_memory);
  free(c);
}

static RegStatus inc_filter(void *p, Domains *dom) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = dom->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("inc_filter: dimensioni dominio/automa incoerenti");

  /* n*m iterations */
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      if (DOM(dom, i, j)) ++c->domsize[i];
    }

    if (c->domsize[i] == 0) return REG_FAIL;
  }

  unsigned int *mark; /* nstates marcature temporanee */
  mark = xcalloc((size_t)Q, sizeof *mark);
  uint8_t *alive; /* (n + 1) * Q */
  alive = xcalloc(2 * (size_t)Q, sizeof *alive);

  /* forward: N_0 = {q0}; N_{i+1} = stati raggiunti da N_i con valori in D_i
   */
  StateSet current = {0};
  StateSet next = {0};
  stateset_add(&current, M->q0);
  unsigned int generation = 1;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      for (size_t k = 0; k < current.len; k++) {
        int qk = current.states[k];
        int qi_deltakj = DFA_NEXT(M, qk, j);
        if (qi_deltakj != UNDEF) {
          if (i == n - 1 && !M->is_final[qi_deltakj]) continue;
          if (mark[qi_deltakj] != generation) {
            mark[qi_deltakj] = generation;
            stateset_add(&next, qi_deltakj);
            if (i == n - 1) alive[(size_t)(n % 2) * Q + qi_deltakj] = 1;
          }
          ArcId arc_id;
          if (!arc_alloc(c, &arc_id))
            DIE("allocazione arco rappresentante stato partenza %d e simbolo "
                "%d fallita",
                qk, j);
          Arc *arc_qkj = &c->arcs[arc_id];
          arc_qkj->vj = j;
          arc_qkj->q_src = qk;
          ArcList *Q_ij = &c->Q_ij[(size_t)i * m + j];
          qij_insert(c, Q_ij, arc_qkj, arc_id);
        }
      }
    }
    StateSet temp = current;
    current = next;
    next = temp;
    next.len = 0;

    next_generation(mark, Q, &generation);
  }

  /* backward: */
  free(mark);
  mark = NULL;
  stateset_free(&current);
  stateset_free(&next);
  for (int i = n - 1; i >= 0; i--) {
    size_t curr_base = (size_t)(i % 2) * Q;
    size_t next_base = (size_t)((i + 1) % 2) * Q;
    memset(&alive[curr_base], 0, (size_t)Q * sizeof *alive);

    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      size_t Qij_idx = (size_t)i * m + j;
      ArcList *Qij = &c->Q_ij[Qij_idx];
      ArcId id = Qij->head;
      while (id != 0) {
        Arc *a = &c->arcs[id];
        ArcId next = a->qij_next;
        int qk = a->q_src;
        int nk = DFA_NEXT(M, qk, j);
        assert(nk != UNDEF);
        if (alive[next_base + nk]) {
          size_t in_idx = (size_t)(i + 1) * Q + nk;
          size_t out_idx = (size_t)i * Q + qk;

          outarc_insert(c, &c->outarcs[out_idx], a, id);
          inarc_insert(c, &c->inarcs[in_idx], a, id);

          alive[curr_base + qk] = 1;
        } else {
          qij_remove(c, Qij, a);
        }
        id = next;
      }
      if (Qij->len == 0) remove_dom_value(c, dom, i, j);
    }
  }
  free(alive);
  return c->empty_domains > 0 ? REG_FAIL : REG_OK;
}

static void propagate(void *p, Domains *dom, int i, int j) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int m = M->nsyms, Q = M->nstates;

  size_t Qij_idx = (size_t)i * m + j;
  ArcList *Qij = &c->Q_ij[Qij_idx];
  ArcId id = Qij->head;
  while (id != 0) {
    Arc *a = &c->arcs[id];
    ArcId next = a->qij_next;
    int qk = a->q_src;
    int nk = DFA_NEXT(M, qk, j);
    assert(nk != UNDEF);

    size_t out_idx = (size_t)i * Q + qk;
    size_t in_idx = (size_t)(i + 1) * Q + nk;

    outarc_remove(c, &c->outarcs[out_idx], a);
    inarc_remove(c, &c->inarcs[in_idx], a);
    qij_remove(c, Qij, a);

    decrement_outdeg(c, dom, i, qk);
    decrement_indeg(c, dom, i + 1, nk);

    id = next;
  }
}

static RegStatus inc_remove_value(void *p, Domains *dom, int i, int j) {
  Ctx *c = p;
  if (dom->n != c->n || dom->m != c->dfa->nsyms)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  if (remove_dom_value(c, dom, i, j)) propagate(c, dom, i, j);
  return c->empty_domains > 0 ? REG_FAIL : REG_OK;
}

static void decrement_indeg(void *p, Domains *dom, int i, int qk) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int m = M->nsyms, Q = M->nstates;

  size_t out_idx = (size_t)i * Q + qk;
  if (c->inarcs[out_idx].len == 0 && i < dom->n) {
    ArcList *outarc_ik = &c->outarcs[out_idx];
    ArcId id = outarc_ik->head;
    while (id) {
      Arc *a = &c->arcs[id];
      ArcId next = a->out_next;
      int vj = a->vj;
      int ql = DFA_NEXT(M, qk, vj);
      size_t in_idx = (size_t)(i + 1) * Q + ql;

      ArcList *Q_ij = &c->Q_ij[(size_t)i * m + vj];
      inarc_remove(c, &c->inarcs[in_idx], a);
      outarc_remove(c, &c->outarcs[out_idx], a);
      qij_remove(c, Q_ij, a);

      id = next;
      if (Q_ij->len == 0) {
        remove_dom_value(c, dom, i, vj);
      }
      decrement_indeg(c, dom, i + 1, ql);
    }
  }
}

static void decrement_outdeg(void *p, Domains *dom, int i, int qk) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int m = M->nsyms, Q = M->nstates;

  size_t in_idx = (size_t)i * Q + qk;
  if (c->outarcs[in_idx].len == 0 && i > 0) {
    ArcList *inarc_ik = &c->inarcs[in_idx];
    ArcId id = inarc_ik->head;
    while (id != 0) {
      Arc *a = &c->arcs[id];
      ArcId next = a->in_next;
      int vj = a->vj;
      int ql = a->q_src;
      size_t out_idx = (size_t)(i - 1) * Q + ql;

      ArcList *Q_iminus1j = &c->Q_ij[(size_t)(i - 1) * m + vj];
      inarc_remove(c, &c->inarcs[in_idx], a);
      outarc_remove(c, &c->outarcs[out_idx], a);
      qij_remove(c, Q_iminus1j, a);

      id = next;
      if (Q_iminus1j->len == 0) {
        remove_dom_value(c, dom, i - 1, vj);
      }
      decrement_outdeg(c, dom, i - 1, ql);
    }
  }
}

static double t_start;

static void cpu_timer_start(void) { t_start = now_sec(); }

static double cpu_timer_end(void) { return now_sec() - t_start; }

const RegularImpl regular_incremental = {
    "cpu_incremental", inc_create,      inc_filter,    inc_remove_value,
    inc_destroy,       cpu_timer_start, cpu_timer_end,
};
