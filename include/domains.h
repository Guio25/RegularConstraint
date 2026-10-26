/* domains.h - domini delle n variabili x_0..x_{n-1}, ciascuno sottoinsieme di {0..m-1}.
 *
 * Rappresentazione DENSA: d[i*m + j] = 1 se il valore j e' nel dominio di x_i.
 * (Un byte per valore: semplice da usare in CUDA; in seguito si potra' passare ai bitset.) */
#ifndef DOMAINS_H
#define DOMAINS_H

#include "common.h"
#include "rng.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      n;   /* numero di variabili */
    int      m;   /* dimensione dell'alfabeto */
    uint8_t *d;   /* n*m */
} Domains;

#define DOM(D, i, j) ((D)->d[(size_t)(i) * (D)->m + (j)])

Domains *domains_create(int n, int m);            /* tutti i valori presenti */
void     domains_free(Domains *D);
Domains *domains_clone(const Domains *D);
void     domains_copy(Domains *dst, const Domains *src);
int      domains_equal(const Domains *A, const Domains *B);
long     domains_size(const Domains *D);          /* numero totale di valori presenti */
int      domains_has_empty(const Domains *D);     /* 1 se qualche dominio e' vuoto */

/* Ogni valore resta con probabilita' p_keep; ogni dominio ha almeno un valore. */
void     domains_randomize(Domains *D, Rng *rng, double p_keep);

#ifdef __cplusplus
}
#endif
#endif
