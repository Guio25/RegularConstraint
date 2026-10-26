/* brute.c - ORACOLO: calcola la GAC per enumerazione di tutte le sequenze.
 * Costo esponenziale: usare solo per istanze minuscole (test di correttezza). */
#include "regular.h"
#include <string.h>

typedef struct {
    const Dfa *dfa;
    const Domains *dom;
    uint8_t *sup;   /* n*m: valore supportato da almeno una sequenza accettata */
    int *path;      /* valori scelti finora */
} Brute;

static void rec(Brute *B, int i, int q) {
    int n = B->dom->n, m = B->dom->m;
    if (i == n) {
        if (B->dfa->is_final[q])
            for (int t = 0; t < n; t++) B->sup[(size_t)t * m + B->path[t]] = 1;
        return;
    }
    for (int j = 0; j < m; j++) {
        if (!DOM(B->dom, i, j)) continue;
        int nq = DFA_NEXT(B->dfa, q, j);
        if (nq == UNDEF) continue;
        B->path[i] = j;
        rec(B, i + 1, nq);
    }
}

RegStatus brute_filter(const Dfa *dfa, Domains *dom) {
    double space = 1.0;
    for (int i = 0; i < dom->n; i++) {
        int c = 0;
        for (int j = 0; j < dom->m; j++) c += DOM(dom, i, j);
        space *= (c ? c : 1);
    }
    if (space > 5e6) DIE("brute_filter: spazio troppo grande (%.0f sequenze)", space);

    Brute B = { dfa, dom, xcalloc((size_t)dom->n * dom->m, 1), xcalloc((size_t)dom->n, sizeof(int)) };
    rec(&B, 0, dfa->q0);
    for (size_t x = 0; x < (size_t)dom->n * dom->m; x++) dom->d[x] &= B.sup[x];
    free(B.sup);
    free(B.path);
    return domains_has_empty(dom) ? REG_FAIL : REG_OK;
}
