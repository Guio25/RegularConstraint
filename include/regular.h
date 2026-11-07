/* regular.h - interfaccia COMUNE a tutte le implementazioni del vincolo
 * regular(x, M).
 *
 * CPU ricalcolo, CPU incrementale, GPU V0, V2, V3... implementano tutte
 * RegularImpl, cosi' test e benchmark restano identici e si confrontano
 * mettendo le versioni in fila.
 *
 * Convenzione: dopo filter() / remove_value() il dominio e' in forma GAC
 * (generalized arc consistency): ogni valore rimasto ha un supporto. */
#ifndef REGULAR_H
#define REGULAR_H

#include "dfa.h"
#include "domains.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  REG_OK = 0,  /* filtraggio riuscito, domini tutti non vuoti */
  REG_FAIL = 1 /* il vincolo non e' soddisfacibile (qualche dominio vuoto) */
} RegStatus;

typedef struct RegularImpl {
  const char *name;

  /* Alloca il contesto (buffer, strutture dati) per n variabili e automa dfa.
   * Restituisce NULL se l'implementazione non e' (ancora) disponibile. */
  void *(*create)(const Dfa *dfa, int n);

  /* Porta dom in forma GAC (modifica dom in place). Equivale ad Alg. 1 del
   * paper. */
  RegStatus (*filter)(void *ctx, Domains *dom);

  /* Precondizione: dom e' gia' GAC. Rimuove il valore j da D_i e ripristina la
   * GAC. Equivale ad Alg. 2-4 del paper (nell'impl. a ricalcolo = rifare
   * filter()). */
  RegStatus (*remove_value)(void *ctx, Domains *dom, int i, int j);

  void (*destroy)(void *ctx);

  void (*timer_start)(void);
  double (*timer_end)(void);
} RegularImpl;

/* Registro di tutte le implementazioni, terminato da NULL (vedi
 * regular_impls.c). */
extern const RegularImpl *const REGULAR_IMPLS[];

/* Oracolo a forza bruta (brute.c): enumera tutte le sequenze. Solo per istanze
 * piccole. */
RegStatus brute_filter(const Dfa *dfa, Domains *dom);

#ifdef __cplusplus
}
#endif
#endif
