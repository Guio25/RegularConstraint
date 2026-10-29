#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "regular.h"
#include "stateset.h"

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
  size_t *domsize;      /* numero di valori presenti in dom[i] */
  size_t empty_domains; /* numero di domini vuoti */
  uint8_t *alive;       /* (n + 1) * Q */
  StateSet *N;          /* n+1 insiemi di stati */
  unsigned int *mark;   /* nstates marcature temporanee */
  Arc *arcs;
  size_t narcs;
  size_t cap_arcs;

  ArcList *Q_ij;    /* n*m (dove m = dfa->nsyms)*/
  ArcList *inarcs;  /* n+1*|Q| (dove |Q| = dfa->nstates) */
  ArcList *outarcs; /* n*|Q| */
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

static void inc_clear(Ctx *c) {
  if (c == NULL) return;

  const int n = c->n;
  const int Q = c->dfa->nstates;
  const int m = c->dfa->nsyms;

  if (c->outarcs != NULL) {
    memset(c->outarcs, 0, (size_t)n * Q * sizeof(*c->outarcs));
  }
  if (c->inarcs != NULL) {
    memset(c->inarcs, 0, (size_t)(n + 1) * Q * sizeof(*c->inarcs));
  }
  if (c->Q_ij != NULL) {
    memset(c->Q_ij, 0, (size_t)n * m * sizeof(*c->Q_ij));
  }
  if (c->alive != NULL) {
    memset(c->alive, 0,
           (size_t)(c->n + 1) * c->dfa->nstates * sizeof *c->alive);
  }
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
  if (needed <= c->cap_arcs) return true;

  if (needed > SIZE_MAX / sizeof *c->arcs) return false;

  size_t new_cap = c->cap_arcs ? c->cap_arcs : 64;

  while (new_cap < needed) {
    if (new_cap > SIZE_MAX / 2) {
      new_cap = needed;
      break;
    }
    new_cap *= 2;
  }

  if (new_cap > SIZE_MAX / sizeof *c->arcs) return false;

  Arc *tmp = realloc(c->arcs, new_cap * sizeof *tmp);
  if (!tmp) return false;

  c->arcs = tmp;
  c->cap_arcs = new_cap;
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
  Ctx *c = xmalloc(sizeof(*c));
  c->arcs = NULL;
  c->narcs = 0;
  c->cap_arcs = 0;
  c->dfa = dfa;
  c->n = n;
  c->mark = NULL;
  c->N = NULL;
  c->domsize = xcalloc((size_t)n, sizeof *c->domsize);
  c->empty_domains = 0;
  c->alive = xcalloc((size_t)(n + 1) * dfa->nstates, sizeof *c->alive);
  c->Q_ij = xcalloc((size_t)n * dfa->nsyms, sizeof *c->Q_ij);
  size_t ntimesQ = (size_t)n * dfa->nstates;
  size_t nplus1timesQ = (size_t)(n + 1) * dfa->nstates;
  c->inarcs = xcalloc(nplus1timesQ, sizeof *c->inarcs);
  c->outarcs = xcalloc(ntimesQ, sizeof *c->outarcs);
  return c;
}

static void inc_destroy(void *p) {
  Ctx *c = p;
  if (c == NULL) return;

  inc_clear(c);

  free(c->Q_ij);
  free(c->inarcs);
  free(c->outarcs);
  free(c->arcs);
  free(c->domsize);
  free(c->alive);
  free(c);
}

static RegStatus inc_filter(void *p, Domains *dom) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  c->empty_domains = 0;

  /* n*m iterations */
  for (int i = 0; i < n; ++i) {
    c->domsize[i] = 0;

    for (int j = 0; j < m; ++j) {
      if (DOM(dom, i, j)) ++c->domsize[i];
    }

    if (c->domsize[i] == 0) ++c->empty_domains;
  }

  inc_clear(c);
  c->mark = xcalloc((size_t)Q, sizeof *c->mark);
  c->N = xcalloc((size_t)n + 1, sizeof *c->N);
  /* forward: N_0 = {q0}; N_{i+1} = stati raggiunti da N_i con valori in D_i
   */
  stateset_add(&c->N[0], M->q0);
  c->alive[M->q0] = 1;
  unsigned int generation = 1;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      for (size_t k = 0; k < c->N[i].len; k++) {
        int qk = c->N[i].states[k];
        int qi_deltakj = DFA_NEXT(M, qk, j);
        if (qi_deltakj != UNDEF) {
          if (i == n - 1 && !M->is_final[qi_deltakj]) continue;
          if (c->mark[qi_deltakj] != generation) {
            c->mark[qi_deltakj] = generation;
            stateset_add(&c->N[i + 1], qi_deltakj);
            c->alive[(size_t)(i + 1) * Q + qi_deltakj] = 1;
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
    next_generation(c->mark, Q, &generation);
  }

  /* backward: */
  free(c->mark);
  c->mark = NULL;
  for (int i = 0; i <= n; ++i) stateset_free(&c->N[i]);
  free(c->N);
  c->N = NULL;
  for (int i = n - 1; i >= 0; i--) {
    memset(&c->alive[(size_t)i * Q], 0, (size_t)Q * sizeof *c->alive);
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
        if (c->alive[(size_t)(i + 1) * Q + nk]) {
          size_t in_idx = (size_t)(i + 1) * Q + nk;
          size_t out_idx = (size_t)i * Q + qk;

          outarc_insert(c, &c->outarcs[out_idx], a, id);
          inarc_insert(c, &c->inarcs[in_idx], a, id);

          c->alive[(size_t)i * Q + qk] = 1;
        } else {
          qij_remove(c, Qij, a);
        }
        id = next;
      }
      if (Qij->len == 0) remove_dom_value(c, dom, i, j);
    }
  }
  return c->empty_domains > 0 ? REG_FAIL : REG_OK;
}

static void propagate(void *p, Domains *dom, int i, int j) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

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
  if (remove_dom_value(c, dom, i, j)) propagate(c, dom, i, j);
  return c->empty_domains > 0 ? REG_FAIL : REG_OK;
}

static void decrement_indeg(void *p, Domains *dom, int i, int qk) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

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
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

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

const RegularImpl regular_incremental = {
    "cpu_incremental", inc_create, inc_filter, inc_remove_value, inc_destroy};
