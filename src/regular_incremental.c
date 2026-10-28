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

#include "hashset.h"
#include "regular.h"
#include "stateset.h"

typedef struct Arc Arc;

struct Arc {
  int vj;
  int q_src;
  HashSet *Q_ij;
  Arc *twin;
  Arc *next;
  Arc *prev;
};

typedef struct {
  const Dfa *dfa;
  int n;
  StateSet *N;        /* n+1 insiemi di stati */
  unsigned int *mark; /* nstates marcature temporanee */
  HashSet *Q_ij;      /* n*m (dove m = dfa->nsyms)*/
  Arc **inarcs;       /* n*|Q| (dove |Q| = dfa->nstates) */
  Arc **outarcs;      /* n*|Q| */
  int *indeg;         /* n*|Q| */
  int *outdeg;        /* n*|Q| */
} Ctx;

static Ctx *inc_create(const Dfa *dfa, int n) {
  Ctx *c = xmalloc(sizeof(*c));
  c->dfa = dfa;
  c->n = n;
  c->N = xmalloc((n + 1) * sizeof *c->N);
  c->mark = xmalloc(dfa->nstates * sizeof *c->mark);
  c->Q_ij = xmalloc((size_t)n * dfa->nsyms * sizeof *c->Q_ij);
  size_t ntimesQ = (size_t)n * dfa->nstates;
  size_t nplus1timesQ = (size_t)(n + 1) * dfa->nstates;
  c->inarcs = xmalloc(ntimesQ * sizeof *c->inarcs);
  c->outarcs = xmalloc(ntimesQ * sizeof *c->outarcs);
  c->indeg = xmalloc(nplus1timesQ * sizeof *c->indeg);
  c->outdeg = xmalloc(nplus1timesQ * sizeof *c->outdeg);
  return c;
}

static void inc_destroy(void *p) {
  Ctx *c = p;
  if (!c) return;
  for (int i = 0; i <= c->n; ++i) {
    stateset_free(&c->N[i]);
  }
  free(c->N);
  free(c->mark);
  for (size_t k = 0; k < (size_t)c->n * c->dfa->nsyms; k++) {
    hashset_free(&c->Q_ij[k]);
  }
  free(c->Q_ij);
  for (size_t i = 0; i < (size_t)c->n * c->dfa->nstates; ++i) {
    Arc *a = c->outarcs[i];

    while (a != NULL) {
      Arc *next = a->next;
      free(a->twin);
      free(a);
      a = next;
    }
  }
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

  for (size_t k = 0; k < (size_t)n * m; k++) {
    hashset_init(&c->Q_ij[k]);
  }
  size_t ntimesQ = (size_t)n * Q;
  memset(c->indeg, 0, ntimesQ * sizeof *c->indeg);
  memset(c->outdeg, 0, ntimesQ * sizeof *c->outdeg);
  memset(c->mark, 0, (size_t)Q * sizeof *c->mark);

  for (int i = 0; i <= n; ++i) {
    c->N[i].states = NULL;
    c->N[i].len = 0;
    c->N[i].cap = 0;
  }

  for (size_t i = 0; i < ntimesQ; i++) {
    c->inarcs[i] = NULL;
    c->outarcs[i] = NULL;
  }

  /* forward: N_0 = {q0}; N_{i+1} = stati raggiunti da N_i con valori in D_i */
  stateset_add(&c->N[0], M->q0);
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
          }
          hashset_add(&c->Q_ij[(size_t)i * m + j], qk);
        }
      }
    }
    next_generation(&c->mark, Q, &generation);
  }

  /* backward: */
  memset(c->mark, 0, (size_t)Q * sizeof *c->mark);
  generation = 1;
  for (int i = n - 1; i >= 0; i--) {
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      size_t Qij_idx = (size_t)i * m + j;
      HashSet *Qij_set = &c->Q_ij[Qij_idx];
      for (size_t k = 0; k < Qij_set->cap; k++) {
        if (Qij_set->slots[k].state != OCCUPIED) continue;
        int qk = Qij_set->slots[k].key;
        int nk = DFA_NEXT(M, qk, j);
        assert(nk != UNDEF);
        if (stateset_contains(&c->N[i + 1], nk)) {
          size_t in_idx = (size_t)(i + 1) * Q + nk;
          size_t out_idx = (size_t)i * Q + qk;
          Arc *out = xmalloc(sizeof *out);
          Arc *in = xmalloc(sizeof *in);
          out->vj = j;
          in->vj = j;
          out->Q_ij = &c->Q_ij[Qij_idx];
          in->Q_ij = &c->Q_ij[Qij_idx];
          out->twin = in;
          in->twin = out;
          in->q_src = qk;
          out->q_src = qk;

          insert_head(&c->outarcs[out_idx], out);
          insert_head(&c->inarcs[in_idx], in);

          ++c->outdeg[out_idx];
          ++c->indeg[in_idx];
          c->mark[qk] = generation;
        } else {
          hashset_remove(Qij_set, qk);
        }
      }
      if (Qij_set->len == 0) DOM(dom, i, j) = 0;
    }
    size_t k = 0;
    while (k < c->N[i].len) {
      int qk = c->N[i].states[k];
      if (c->mark[qk] != generation) {
        stateset_remove(&c->N[i], qk);
      } else {
        ++k;
      }
    }
    next_generation(&c->mark, Q, &generation);
  }
  return domains_has_empty(dom) ? REG_FAIL : REG_OK;
}  // end

static void decrement_indeg(void *p, Domains *dom, int i, int qk) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  size_t out_idx = (size_t)i * Q + qk;
  --c->indeg[out_idx];
  if (c->indeg[out_idx] == 0 && i < dom->n) {
    Arc *outarc_ik = c->outarcs[out_idx];
    while (outarc_ik) {
      Arc *next_node = outarc_ik->next;
      int vj = outarc_ik->vj;
      int ql = DFA_NEXT(M, qk, vj);
      size_t in_idx = (size_t)(i + 1) * Q + ql;
      Arc *in = outarc_ik->twin;
      assert(in != NULL && in->twin == outarc_ik);

      unlink_arc(&c->inarcs[in_idx], in);
      unlink_arc(&c->outarcs[out_idx], outarc_ik);
      HashSet *Qij_set = outarc_ik->Q_ij;
      free(in);
      free(outarc_ik);
      outarc_ik = next_node;
      hashset_remove(Qij_set, qk);
      if (Qij_set->len == 0) {
        DOM(dom, i, vj) = 0;
      }
      decrement_indeg(c, dom, i + 1, ql);
    }
    free(outarc_ik);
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
    Arc *inarc_ik = c->inarcs[in_idx];
    while (inarc_ik) {
      Arc *next_node = inarc_ik->next;
      int vj = inarc_ik->vj;
      int ql = inarc_ik->q_src;
      size_t out_idx = (size_t)(i - 1) * Q + ql;
      Arc *out = inarc_ik->twin;
      assert(out != NULL && out->twin == inarc_ik);

      unlink_arc(&c->outarcs[out_idx], out);
      unlink_arc(&c->inarcs[in_idx], inarc_ik);
      HashSet *Qiminus1j_set = out->Q_ij;
      free(inarc_ik);
      free(out);
      inarc_ik = next_node;
      hashset_remove(Qiminus1j_set, ql);
      if (Qiminus1j_set->len == 0) {
        DOM(dom, i - 1, vj) = 0;
      }
      decrement_outdeg(c, dom, i - 1, ql);
    }
    free(inarc_ik);
  }
}

static void propagate(void *p, Domains *dom, int i, int j) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  size_t Qij_idx = (size_t)i * m + j;
  HashSet *Qij_set = &c->Q_ij[Qij_idx];
  for (size_t k = 0; k < Qij_set->cap; k++) {
    if (Qij_set->slots[k].state != OCCUPIED) continue;
    int qk = Qij_set->slots[k].key;
    int nk = DFA_NEXT(M, qk, j);
    assert(nk != UNDEF);

    size_t out_idx = (size_t)i * Q + qk;
    size_t in_idx = (size_t)(i + 1) * Q + nk;

    Arc *outarcs_ik = c->outarcs[out_idx];
    Arc *out_a = outarcs_ik;
    while (out_a != NULL && out_a->vj != j) out_a = out_a->next;
    assert(out_a != NULL);

    Arc *in_a = out_a->twin;
    assert(in_a != NULL && in_a->twin == out_a);

    unlink_arc(&c->outarcs[out_idx], out_a);
    unlink_arc(&c->inarcs[in_idx], in_a);
    decrement_outdeg(c, dom, i, qk);
    decrement_indeg(c, dom, i + 1, nk);

    free(out_a);
    free(in_a);
  }
  hashset_free(Qij_set);
}

static void unlink_arc(Arc **head, Arc *a) {
  if (a->prev != NULL)
    a->prev->next = a->next;
  else
    *head = a->next;

  if (a->next != NULL) a->next->prev = a->prev;

  a->next = NULL;
  a->prev = NULL;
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

void insert_head(Arc **head, Arc *a) {
  a->prev = NULL;
  a->next = *head;

  if (*head != NULL) {
    (*head)->prev = a;
  }

  *head = a;
}

static RegStatus inc_remove_value(void *p, Domains *dom, int i, int j) {
  DOM(dom, i, j) = 0;
  propagate(p, dom, i, j);
  return domains_has_empty(dom) ? REG_FAIL : REG_OK;
}

const RegularImpl regular_incremental = {
    "cpu_incremental", inc_create, inc_filter, inc_remove_value, inc_destroy};
