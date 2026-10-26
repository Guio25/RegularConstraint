/* dfa.h - automa a stati finiti deterministico M = (Q, Sigma, delta, q0, F).
 *
 * Stati: 0..nstates-1.  Simboli (valori): 0..nsyms-1.
 * delta e' una tabella piatta nstates*nsyms (row-major, simbolo piu' veloce):
 *     delta[k*nsyms + j] = stato di arrivo, oppure UNDEF.
 * Questo e' lo stesso layout che copieremo in constant memory sulla GPU. */
#ifndef DFA_H
#define DFA_H

#include "common.h"
#include "rng.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  int nstates;       /* |Q| */
  int nsyms;         /* |Sigma| = m */
  int q0;            /* stato iniziale */
  int *delta;        /* nstates*nsyms */
  uint8_t *is_final; /* nstates, 0/1 */
} Dfa;

#define DFA_NEXT(d, k, j) ((d)->delta[(size_t)(k) * (d)->nsyms + (j)])

Dfa *dfa_create(int nstates, int nsyms); /* tutto UNDEF, nessun finale */
void dfa_free(Dfa *d);

/* Automa casuale come negli esperimenti del paper:
 * p_undef = frazione di transizioni non definite (paper: 0.30),
 * p_final = frazione di stati finali (paper: 0.50). */
Dfa *dfa_random(int nstates, int nsyms, double p_undef, double p_final,
                Rng *rng);

/* Esempio 1 del paper: aa*bb*aa* + c*  su {a=0,b=1,c=2}. */
Dfa *dfa_paper_example1(void);

/* 1 se la stringa word[0..n) e' accettata. */
int dfa_accepts(const Dfa *d, const int *word, int n);

/* Persistenza in formato testo (per condividere istanze con la parte GPU). */
int dfa_save(const Dfa *d, const char *path);
Dfa *dfa_load(const char *path);

#ifdef __cplusplus
}
#endif
#endif
