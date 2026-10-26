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
#include <string.h>

#include "regular.h"

typedef struct {
  int *states; /* Stati effettivamente presenti */
  size_t len;  /* Numero di stati presenti */
  size_t cap;  /* Capacità allocata */
} StateSet;

typedef struct Arc {
  int nsym;
  int *Q_ij;
  Arc *twin;
  Arc *next;
  Arc *prev;
} Arc;

typedef struct {
  const Dfa *dfa;
  int n;
  StateSet *N;        /* n+1 insiemi di stati */
  unsigned int *mark; /* nstates marcature temporanee */
  StateSet *Q_ij;     /* n*m (dove m = dfa->nsyms)*/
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
  free(c->N);
  free(c->mark);
  free(c->Q_ij);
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
    c->Q_ij[k].states = NULL;
    c->Q_ij[k].len = 0;
    c->Q_ij[k].cap = 0;
  }
  size_t ntimesQ = (size_t)n * Q;
  memset(c->indeg, 0, ntimesQ * sizeof *c->indeg);
  memset(c->outdeg, 0, ntimesQ * sizeof *c->outdeg);
  memset(c->mark, 0, (size_t)Q * sizeof *c->mark);

  for (size_t i = 0; i < ntimesQ; i++) {
    if (i <= n) {
      c->N[i].states = NULL;
      c->N[i].len = 0;
      c->N[i].cap = 0;
    }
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
        int qi_deltakj = DFA_NEXT(M, k, j);
        if (qi_deltakj != UNDEF) {
          if (c->mark[qi_deltakj] != generation) {
            c->mark[qi_deltakj] = generation;
            stateset_add(&c->N[i + 1], qi_deltakj);
          }
          stateset_add(&c->Q_ij[(size_t)i * m + j], k);
        }
      }
    }
    next_generation(&c->mark, Q, &generation);
  }

}  // end

static void stateset_add(StateSet *s, int q) {
  if (s->len == s->cap) {
    size_t newcap = s->cap == 0 ? 1 : s->cap * 2;

    int *tmp = realloc(s->states, newcap * sizeof *s->states);
    if (tmp == NULL) DIE("allocazione fallita");

    s->states = tmp;
    s->cap = newcap;
  }

  s->states[s->len++] = q;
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

const RegularImpl regular_incremental = {"cpu_incremental", inc_create, NULL,
                                         NULL, NULL};
