/* regular_recompute.c - CPU di riferimento: filtraggio GAC "da zero" a ogni
 * chiamata.
 *
 * Stesso schema che useremo su GPU (V0): array densi invece di liste collegate.
 *   reach[i*Q + k] = 1  se lo stato k e' raggiungibile al layer i   (fase
 * forward: N_i) alive[i*Q + k] = 1  se k in N_i e da k si arriva a uno stato
 * finale  (fase backward) Un valore j in D_i e' supportato se esiste k con
 * reach[i][k], delta(k,j) definita e alive[i+1][delta(k,j)]  (e' esattamente il
 * Lemma 1 del paper). Costo O(n*m*|Q|) per chiamata. */
#include <string.h>

#include "regular.h"
#include "timing.h"

typedef struct {
  const Dfa *dfa;
  int n;
  uint8_t *reach; /* (n+1)*Q */
  uint8_t *alive; /* (n+1)*Q */
} Ctx;

static void *rc_create(const Dfa *dfa, int n) {
  Ctx *c = xmalloc(sizeof *c);
  c->dfa = dfa;
  c->n = n;
  c->reach = xmalloc((size_t)(n + 1) * dfa->nstates);
  c->alive = xmalloc((size_t)(n + 1) * dfa->nstates);
  return c;
}

static void rc_destroy(void *p) {
  Ctx *c = p;
  if (!c) return;
  free(c->reach);
  free(c->alive);
  free(c);
}

static RegStatus rc_filter(void *p, Domains *dom) {
  Ctx *c = p;
  const Dfa *M = c->dfa;
  const int n = c->n, m = M->nsyms, Q = M->nstates;
  if (dom->n != n || dom->m != m)
    DIE("rc_filter: dimensioni dominio/automa incoerenti");

  memset(c->reach, 0, (size_t)(n + 1) * Q);
  memset(c->alive, 0, (size_t)(n + 1) * Q);

  /* forward: N_0 = {q0}; N_{i+1} = stati raggiunti da N_i con valori in D_i */
  c->reach[M->q0] = 1;
  for (int i = 0; i < n; i++) {
    const uint8_t *cur = c->reach + (size_t)i * Q;
    uint8_t *nxt = c->reach + (size_t)(i + 1) * Q;
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      for (int k = 0; k < Q; k++) {
        if (!cur[k]) continue;
        int nk = DFA_NEXT(M, k, j);
        if (nk != UNDEF) nxt[nk] = 1;
      }
    }
  }

  /* backward: alive_n = N_n ∩ F; poi per layer decrescenti si validano i
   * supporti */
  for (int k = 0; k < Q; k++)
    c->alive[(size_t)n * Q + k] = c->reach[(size_t)n * Q + k] && M->is_final[k];

  for (int i = n - 1; i >= 0; i--) {
    const uint8_t *cur = c->reach + (size_t)i * Q;
    const uint8_t *nxtAlive = c->alive + (size_t)(i + 1) * Q;
    uint8_t *curAlive = c->alive + (size_t)i * Q;
    for (int j = 0; j < m; j++) {
      if (!DOM(dom, i, j)) continue;
      int supported = 0;
      for (int k = 0; k < Q; k++) {
        if (!cur[k]) continue;
        int nk = DFA_NEXT(M, k, j);
        if (nk != UNDEF && nxtAlive[nk]) {
          curAlive[k] = 1;
          supported = 1;
        }
      }
      if (!supported)
        DOM(dom, i, j) = 0; /* Q_ij vuoto: valore non supportato */
    }
  }
  return domains_has_empty(dom) ? REG_FAIL : REG_OK;
}

static RegStatus rc_remove_value(void *p, Domains *dom, int i, int j) {
  DOM(dom, i, j) = 0;
  return rc_filter(p, dom); /* nessun incrementale: si ricalcola tutto */
}

static double rc_t_start;

static void rc_cpu_timer_start(void) { rc_t_start = now_sec(); }

static double rc_cpu_timer_end(void) { return now_sec() - rc_t_start; }

const RegularImpl regular_recompute = {
    "cpu_recompute", rc_create,          rc_filter,        rc_remove_value,
    rc_destroy,      rc_cpu_timer_start, rc_cpu_timer_end,
};
