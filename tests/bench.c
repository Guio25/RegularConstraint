/* bench.c - benchmark semplice: confronta tutte le implementazioni su istanze
 * casuali come nel paper.
 *
 * Per ogni istanza soddisfacibile:
 *   1. si misura filter() su domini pieni;
 *   2. si simula una ricerca: per K volte si sceglie una variabile a caso, si
 *      sceglie a caso un valore del suo dominio e lo si "assegna", cioe' si
 *      chiama remove_value su tutti gli altri valori di quel dominio.
 *      Si cronometra l'assegnamento intero.
 *
 * Uso: bin/bench [n] [m] [Q] [reps] [assegnamenti] [seed]
 * Output CSV: impl,n,m,Q,reps,filter_ms,per_assign_us,per_removal_us */
#include <string.h>

#include "regular.h"
#include "timing.h"

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 50;
  int m = argc > 2 ? atoi(argv[2]) : 10;
  int Q = argc > 3 ? atoi(argv[3]) : 40;
  int reps = argc > 4 ? atoi(argv[4]) : 30;
  int K = argc > 5 ? atoi(argv[5]) : 20; /* assegnamenti simulati per istanza */
  uint64_t seed = argc > 6 ? (uint64_t)atoll(argv[6]) : 1;

  printf("impl,n,m,Q,reps,filter_ms,per_assign_us,per_removal_us\n");
  for (int k = 0; REGULAR_IMPLS[k]; k++) {
    const RegularImpl *impl = REGULAR_IMPLS[k];
    double t_filter = 0, t_assign = 0;
    long n_assign = 0, n_rem = 0;
    int done = 0;
    Rng rng;
    rng_seed(&rng, seed); /* stessa sequenza di istanze per ogni impl */

    for (int r = 0; r < reps; r++) {
      Dfa *M = NULL;
      Domains *D = NULL;
      void *ctx = NULL;

      uint8_t unavailable = 0;
      /* genera un'istanza soddisfacibile (riprova se l'automa e' ostile) */
      for (int tries = 0; tries < 100; tries++) {
        M = dfa_random(Q, m, 0.30, 0.50, &rng);
        D = domains_create(n, m);
        ctx = impl->create ? impl->create(M, n) : NULL;
        if (!ctx) {
          unavailable = 1;
          break;
        }
        // double t0 = now_sec();
        impl->timer_start();
        RegStatus st = impl->filter(ctx, D);
        double dt = impl->timer_end();
        // double dt = now_sec() - t0;
        if (st == REG_OK) {
          t_filter += dt; /* si contano solo le istanze valide */
          break;
        }
        impl->destroy(ctx);
        ctx = NULL;
        dfa_free(M);
        domains_free(D);
        M = NULL;
        D = NULL;
      }
      if (!ctx) {
        if (M) dfa_free(M);
        if (D) domains_free(D);
        if (unavailable) break;
        fprintf(stderr,
                "# %s: nessuna istanza valida dopo 100 tentativi (ripetizione "
                "%d)\n",
                impl->name, r);
        continue;
      }
      done++;

      /* ricerca simulata: K assegnamenti di variabili scelte a caso */
      uint8_t failed = 0;
      for (int a = 0; a < K && !failed; a++) {
        int i = rng_int(&rng, n);

        int cnt = 0; /* quanti valori ha ancora il dominio di x_i */
        for (int j = 0; j < m; j++) cnt += DOM(D, i, j);
        if (cnt <= 1) continue;

        int pick = rng_int(&rng, cnt), keep = -1; /* valore scelto */
        for (int j = 0; j < m; j++)
          if (DOM(D, i, j) && pick-- == 0) {
            keep = j;
            break;
          }

        /* assegnamento = rimuovere tutti gli altri valori del dominio */
        double t0 = now_sec();
        for (int j = 0; j < m; j++) {
          if (j == keep || !DOM(D, i, j)) continue;
          n_rem++;
          if (impl->remove_value(ctx, D, i, j) == REG_FAIL) {
            failed = 1; /* non dovrebbe succedere: dopo la GAC ogni valore ha
                           un supporto */
            break;
          }
        }
        t_assign += now_sec() - t0;
        n_assign++;
      }
      if (failed)
        fprintf(stderr,
                "# %s: ANOMALIA: vincolo fallito durante un assegnamento\n",
                impl->name);

      impl->destroy(ctx);
      dfa_free(M);
      domains_free(D);
    }
    if (!done) {
      fprintf(stderr, "# %s: non disponibile, saltata\n", impl->name);
      continue;
    }
    printf("%s,%d,%d,%d,%d,%.4f,%.3f,%.3f\n", impl->name, n, m, Q, done,
           1e3 * t_filter / done, n_assign ? 1e6 * t_assign / n_assign : 0.0,
           n_rem ? 1e6 * t_assign / n_rem : 0.0);
  }
  return 0;
}
