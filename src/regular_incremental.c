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
#include <limits.h>
#include <stdbool.h>
#include <string.h>

#include "hashset.h"
#include "regular.h"
#include "stateset.h"

typedef struct Arc Arc;

struct Arc {
  int vj;
  StateSet *Q_ij;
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
  c->inarcs = xmalloc(ntimesQ * sizeof *c->inarcs);
  c->outarcs = xmalloc(ntimesQ * sizeof *c->outarcs);
  c->indeg = xmalloc(ntimesQ * sizeof *c->indeg);
  c->outdeg = xmalloc(ntimesQ * sizeof *c->outdeg);
  return c;
}

static void rc_destroy(void *p) {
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

static RegStatus rc_filter(void *p, Domains *dom) {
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
      size_t Qij_idx = (size_t)i * m + j;
      HashSet *Qij_set = &c->Q_ij[Qij_idx];
      for (size_t k = 0; k < Qij_set->cap; k++) {
        if (Qij_set->slots[k].state != OCCUPIED) continue;
        int qk = Qij_set->slots[k].key;
        int nk = DFA_NEXT(M, qk, j);
        if (nk != UNDEF && stateset_contains(&c->N[i + 1], nk)) {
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

          insert_head(&c->outarcs[out_idx], out);
          insert_head(&c->inarcs[in_idx], in);

          c->outdeg[out_idx]++;
          c->indeg[in_idx]++;
          c->mark[qk] = generation;
        } else {
          hashset_remove(Qij_set, qk);
        }
      }
    }
    /* TODO: check BUG*/
    for (int k = 0; k < c->N[i].len; k++) {
      int qk = c->N[i].states[k];
      if (c->mark[qk] != generation) stateset_remove(&c->N[i], qk);
    }
    next_generation(&c->mark, Q, &generation);
  }
}  // end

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

const RegularImpl regular_incremental = {"cpu_incremental", inc_create, NULL,
                                         NULL, NULL};
