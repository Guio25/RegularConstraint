/* regular_incremental.c - TODO (giorni 3-4): Alg. 1-4 del paper con strutture
 * incrementali.
 *
 * Finche' create() restituisce NULL l'implementazione viene saltata da test e
 * bench.
 *
 * Strutture dati suggerite (vedi paper, sez. 3):
 *   - Qsup[i][j]  : insieme degli stati k con arco (k -> delta(k,j)) al layer i
 * (n*m insiemi)
 *   - indeg[i][k] : grado entrante del nodo q_k al layer i   (i = 1..n)
 *   - outdeg[i][k]: grado uscente   del nodo q_k al layer i   (i = 0..n-1)
 *   - inarcs / outarcs: liste per nodo (o array dinamici); ogni arco e' (i, k,
 * j), la destinazione e' DFA_NEXT(M,k,j), quindi basta memorizzare (k,j).
 *   - trail per il ripristino in backtracking (se vuoi supportare il "undo").
 *
 * Passi:
 *   1. filter(): costruire il grafo come regular_recompute, ma salvando archi e
 * gradi.
 *   2. remove_value(i,j): propagate(i,j) = Alg. 2; poi decrement_outdeg /
 * decrement_indeg (Alg. 3-4) rimuovono a cascata archi e valori; ogni volta che
 * Qsup[i][j] diventa vuoto -> DOM(dom,i,j)=0 e, se un dominio si svuota,
 * REG_FAIL.
 *
 * Controllo di correttezza: gli stessi test di test_regular.c (confronto con
 * oracolo e CPU). */
#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <string.h>

#include "regular.h"
#include "stateset.h"

typedef struct Arc Arc;

struct Arc {
  int vj;
  int q_src;
  Arc *twin;

  Arc *out_prev, *out_next;
  Arc *in_prev, *in_next;
  Arc *qij_prev, *qij_next;
};

typedef struct {
  Arc *head;
  size_t len;
} ArcList;

typedef struct {
  const Dfa *dfa;
  int n;
  size_t *domsize;         /* numero di valori presenti in dom[i] */
  size_t empty_domains;    /* numero di domini vuoti */
  unsigned char *n_member; /* (n + 1) * Q */
  StateSet *N;             /* n+1 insiemi di stati */
  unsigned int *mark;      /* nstates marcature temporanee */
  ArcList *Q_ij;           /* n*m (dove m = dfa->nsyms)*/
  ArcList *inarcs;         /* n+1*|Q| (dove |Q| = dfa->nstates) */
  ArcList *outarcs;        /* n*|Q| */
  int *indeg;              /* n+1*|Q| */
  int *outdeg;             /* n*|Q| */
} Ctx;

#define ARC_LIST_INSERT_IMPL(list, a, prev_field, next_field) \
  do {                                                        \
    (a)->prev_field = NULL;                                   \
    (a)->next_field = (list)->head;                           \
    if ((list)->head != NULL) (list)->head->prev_field = (a); \
    (list)->head = (a);                                       \
    (list)->len++;                                            \
  } while (0)

static void qij_insert(ArcList *list, Arc *a) {
  ARC_LIST_INSERT_IMPL(list, a, qij_prev, qij_next);
}

static void inarc_insert(ArcList *list, Arc *a) {
  ARC_LIST_INSERT_IMPL(list, a, in_prev, in_next);
}

static void outarc_insert(ArcList *list, Arc *a) {
  ARC_LIST_INSERT_IMPL(list, a, out_prev, out_next);
}

#define ARC_LIST_REMOVE_IMPL(list, a, prev_field, next_field) \
  do {                                                        \
    if ((a)->prev_field != NULL)                              \
      (a)->prev_field->next_field = (a)->next_field;          \
    else                                                      \
      (list)->head = (a)->next_field;                         \
                                                              \
    if ((a)->next_field != NULL)                              \
      (a)->next_field->prev_field = (a)->prev_field;          \
                                                              \
    (a)->prev_field = NULL;                                   \
    (a)->next_field = NULL;                                   \
    (list)->len--;                                            \
  } while (0)

static void outarc_remove(ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(list, a, out_prev, out_next);
}

static void inarc_remove(ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(list, a, in_prev, in_next);
}

static void qij_remove(ArcList *list, Arc *a) {
  ARC_LIST_REMOVE_IMPL(list, a, qij_prev, qij_next);
}
static void arc_free_pair(Arc *a) {
  if (a == NULL) return;

  Arc *twin = a->twin;

  a->twin = NULL;

  if (twin != NULL) twin->twin = NULL;

  free(a);
  free(twin);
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

  if (c->N != NULL) {
    for (int i = 0; i <= n; ++i) stateset_free(&c->N[i]);
  }

  if (c->outarcs != NULL) {
    for (size_t idx = 0; idx < (size_t)n * Q; ++idx) {
      Arc *a = c->outarcs[idx].head;

      while (a != NULL) {
        Arc *next = a->out_next;
        arc_free_pair(a);
        a = next;
      }

      c->outarcs[idx].head = NULL;
      c->outarcs[idx].len = 0;
    }
  }

  if (c->inarcs != NULL) {
    memset(c->inarcs, 0, (size_t)(n + 1) * Q * sizeof(*c->inarcs));
  }
  if (c->Q_ij != NULL) {
    memset(c->Q_ij, 0, (size_t)n * m * sizeof(*c->Q_ij));
  }
  if (c->indeg != NULL) {
    memset(c->indeg, 0, (size_t)(n + 1) * Q * sizeof(*c->indeg));
  }
  if (c->outdeg != NULL) {
    memset(c->outdeg, 0, (size_t)n * Q * sizeof(*c->outdeg));
  }
  if (c->mark != NULL) {
    memset(c->mark, 0, (size_t)Q * sizeof(*c->mark));
  }
  if (c->n_member != NULL) {
    memset(c->n_member, 0,
           (size_t)(c->n + 1) * c->dfa->nstates * sizeof *c->n_member);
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

static void *inc_create(const Dfa *dfa, int n) {
  Ctx *c = xmalloc(sizeof(*c));
  c->dfa = dfa;
  c->n = n;
  c->domsize = xcalloc((size_t)n, sizeof *c->domsize);
  c->empty_domains = 0;
  c->N = xcalloc(n + 1, sizeof *c->N);
  c->n_member = xcalloc((size_t)(n + 1) * dfa->nstates, sizeof *c->n_member);
  c->mark = xcalloc(dfa->nstates, sizeof *c->mark);
  c->Q_ij = xcalloc((size_t)n * dfa->nsyms, sizeof *c->Q_ij);
  size_t ntimesQ = (size_t)n * dfa->nstates;
  size_t nplus1timesQ = (size_t)(n + 1) * dfa->nstates;
  c->inarcs = xcalloc(nplus1timesQ, sizeof *c->inarcs);
  c->outarcs = xcalloc(ntimesQ, sizeof *c->outarcs);
  c->indeg = xcalloc(nplus1timesQ, sizeof *c->indeg);
  c->outdeg = xcalloc(ntimesQ, sizeof *c->outdeg);
  return c;
}

static void inc_destroy(void *p) {
  Ctx *c = p;
  if (c == NULL) return;

  inc_clear(c);

  free(c->N);
  free(c->mark);
  free(c->Q_ij);
  free(c->inarcs);
  free(c->outarcs);
  free(c->indeg);
  free(c->outdeg);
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
  /* forward: N_0 = {q0}; N_{i+1} = stati raggiunti da N_i con valori in D_i
   */
  stateset_add(&c->N[0], M->q0);
  c->n_member[M->q0] = 1;
  unsigned int generation = 1;

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      for (int k = 0; k < c->N[i].len; k++) {
        int qk = c->N[i].states[k];
        int qi_deltakj = DFA_NEXT(M, qk, j);
        if (qi_deltakj != UNDEF) {
          if (i == n - 1 && !M->is_final[qi_deltakj]) continue;
          if (c->mark[qi_deltakj] != generation) {
            c->mark[qi_deltakj] = generation;
            stateset_add(&c->N[i + 1], qi_deltakj);
            c->n_member[(size_t)(i + 1) * Q + qi_deltakj] = 1;
          }
          Arc *arc_qkj = xcalloc(1, sizeof *arc_qkj);
          arc_qkj->vj = j;
          arc_qkj->q_src = qk;
          arc_qkj->twin = NULL;
          arc_qkj->out_prev = NULL;
          arc_qkj->out_next = NULL;
          arc_qkj->in_prev = NULL;
          arc_qkj->in_next = NULL;
          arc_qkj->qij_prev = NULL;
          arc_qkj->qij_next = NULL;
          ArcList *Q_ij = &c->Q_ij[(size_t)i * m + j];
          qij_insert(Q_ij, arc_qkj);
        }
      }
    }
    next_generation(c->mark, Q, &generation);
  }

  /* backward: */
  memset(c->mark, 0, (size_t)Q * sizeof *c->mark);
  generation = 1;
  for (int i = n - 1; i >= 0; i--) {
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      size_t Qij_idx = (size_t)i * m + j;
      ArcList *Qij = &c->Q_ij[Qij_idx];
      Arc *a = Qij->head;
      while (a) {
        Arc *next = a->qij_next;
        int qk = a->q_src;
        int nk = DFA_NEXT(M, qk, j);
        assert(nk != UNDEF);
        if (c->n_member[(size_t)(i + 1) * Q + nk]) {
          size_t in_idx = (size_t)(i + 1) * Q + nk;
          size_t out_idx = (size_t)i * Q + qk;
          Arc *in_a = xcalloc(1, sizeof *in_a);
          in_a->vj = a->vj;
          a->twin = in_a;
          in_a->twin = a;
          in_a->q_src = a->q_src;

          outarc_insert(&c->outarcs[out_idx], a);
          inarc_insert(&c->inarcs[in_idx], in_a);

          ++c->outdeg[out_idx];
          ++c->indeg[in_idx];
          c->mark[qk] = generation;
        } else {
          qij_remove(Qij, a);
          free(a);
        }
        a = next;
      }
      if (Qij->len == 0) remove_dom_value(c, dom, i, j);
    }
    StateSet *N_i = &c->N[i];
    size_t k = 0;

    while (k < N_i->len) {
      int qk = N_i->states[k];

      if (c->mark[qk] != generation) {
        N_i->states[k] = N_i->states[N_i->len - 1];
        --N_i->len;
      } else {
        ++k;
      }
    }
    next_generation(c->mark, Q, &generation);
  }
  return c->empty_domains > 0 ? REG_FAIL : REG_OK;
}

static RegStatus inc_remove_value(void *p, Domains *dom, int i, int j) {
  Ctx *c = p;
  if (remove_dom_value(c, dom, i, j)) propagate(c, dom, i, j);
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
  Arc *a = Qij->head;
  while (a) {
    Arc *next = a->qij_next;
    int qk = a->q_src;
    int nk = DFA_NEXT(M, qk, j);
    assert(nk != UNDEF);

    size_t out_idx = (size_t)i * Q + qk;
    size_t in_idx = (size_t)(i + 1) * Q + nk;

    Arc *in_a = a->twin;
    assert(in_a != NULL && in_a->twin == a);

    outarc_remove(&c->outarcs[out_idx], a);
    inarc_remove(&c->inarcs[in_idx], in_a);
    qij_remove(Qij, a);

    decrement_outdeg(c, dom, i, qk);
    decrement_indeg(c, dom, i + 1, nk);

    arc_free_pair(a);
    a = next;
  }
}

static void decrement_indeg(void *p, Domains *dom, int i, int qk) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  size_t out_idx = (size_t)i * Q + qk;
  --c->indeg[out_idx];
  if (c->indeg[out_idx] == 0 && i < dom->n) {
    ArcList *outarc_ik = &c->outarcs[out_idx];
    Arc *head = outarc_ik->head;
    while (head) {
      Arc *next_node = head->out_next;
      int vj = head->vj;
      int ql = DFA_NEXT(M, qk, vj);
      size_t in_idx = (size_t)(i + 1) * Q + ql;
      Arc *in = head->twin;
      assert(in != NULL && in->twin == head);

      ArcList *Q_ij = &c->Q_ij[(size_t)i * m + vj];
      inarc_remove(&c->inarcs[in_idx], in);
      outarc_remove(&c->outarcs[out_idx], head);
      qij_remove(Q_ij, head);

      head = next_node;
      if (Q_ij->len == 0) {
        DOM(dom, i, vj) = 0;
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
  --c->outdeg[in_idx];
  if (c->outdeg[in_idx] == 0 && i > 0) {
    ArcList *inarc_ik = &c->inarcs[in_idx];
    Arc *head = inarc_ik->head;
    while (head) {
      Arc *next_node = head->in_next;
      int vj = head->vj;
      int ql = head->q_src;
      size_t out_idx = (size_t)(i - 1) * Q + ql;
      Arc *out = head->twin;
      assert(out != NULL && out->twin == head);

      ArcList *Q_iminus1j = &c->Q_ij[(size_t)(i - 1) * m + vj];
      inarc_remove(&c->inarcs[in_idx], head);
      outarc_remove(&c->outarcs[out_idx], out);
      qij_remove(Q_iminus1j, out);

      head = next_node;
      if (Q_iminus1j->len == 0) {
        DOM(dom, i - 1, vj) = 0;
      }
      decrement_outdeg(c, dom, i - 1, ql);
    }
  }
}

const RegularImpl regular_incremental = {
    "cpu_incremental", inc_create, inc_filter, inc_remove_value, inc_destroy};
