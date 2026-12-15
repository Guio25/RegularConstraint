/*
 * bench.c: confronta tutte le implementazioni su istanze casuali.
 *
 * Per ogni istanza soddisfacibile:
 *   1. misura filter() su domini pieni;
 *   2. simula una ricerca: per K volte sceglie una variabile a caso,
 *      sceglie un valore del suo dominio e lo assegna rimuovendo tutti
 *      gli altri valori mediante remove_value().
 *
 * Ogni implementazione viene eseguita in un processo separato. In questo
 * modo un abort, un segmentation fault o un errore fatale di una singola
 * implementazione non impedisce di provare quelle successive.
 *
 * Uso:
 *   bin/bench [n] [m] [Q] [density] [reps] [assegnamenti] [seed]
 *
 * Valori predefiniti:
 *   n=50, m=10, Q=40, density=0.30, reps=30,
 *   assegnamenti=20, seed=1.
 *
 * Output CSV:
 *   impl,n,m,Q,reps,density,filter_ms,per_assign_ms,per_removal_ms
 *
 * If a worker fails before producing a complete result, the parent still
 * emits a CSV row with reps=0 and NaN timings.
 *
 * Nota: il programma usa fork()/execvp()/waitpid() e quindi è pensato
 *       per sistemi POSIX (ad es. Linux).
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "regular.h"

/* Codici di uscita del worker. */
enum {
  WORKER_OK = 0,
  WORKER_ERROR = 1,
  WORKER_UNAVAILABLE = 2,
  WORKER_ANOMALY = 3
};

static int parse_int_arg(const char *text, int *value) {
  char *end = NULL;
  long parsed;

  errno = 0;
  parsed = strtol(text, &end, 10);

  if (errno != 0 || end == text || *end != '\0' || parsed < INT32_MIN ||
      parsed > INT32_MAX) {
    return 0;
  }

  *value = (int)parsed;
  return 1;
}

static int parse_density_arg(const char *text, double *value) {
  char *end = NULL;
  double parsed;

  errno = 0;
  parsed = strtod(text, &end);

  if (errno != 0 || end == text || *end != '\0' || !isfinite(parsed) ||
      parsed < 0.0 || parsed > 1.0) {
    return 0;
  }

  *value = parsed;
  return 1;
}

static int parse_seed_arg(const char *text, uint64_t *value) {
  char *end = NULL;
  unsigned long long parsed;

  if (text[0] == '-') {
    return 0;
  }

  errno = 0;
  parsed = strtoull(text, &end, 10);

  if (errno != 0 || end == text || *end != '\0') {
    return 0;
  }

  *value = (uint64_t)parsed;
  return 1;
}

/*
 * Esegue una sola implementazione.
 * Questa funzione viene chiamata esclusivamente nel processo worker.
 */
static int run_one_impl(
    int impl_index,
    int n,
    int m,
    int Q,
    double density,
    int reps,
    int assignments,
    uint64_t seed) {
  const RegularImpl *impl = REGULAR_IMPLS[impl_index];

  double t_filter = 0.0;
  double t_assign = 0.0;
  long n_assign = 0;
  long n_rem = 0;
  int done = 0;

  Rng rng;
  rng_seed(&rng, seed);

  for (int r = 0; r < reps; r++) {
    Dfa *M = NULL;
    Domains *D = NULL;
    void *ctx = NULL;
    int unavailable = 0;

    /* Genera un'istanza soddisfacibile; riprova se filter() fallisce. */
    for (int tries = 0; tries < 100; tries++) {
      M = dfa_random(Q, m, density, 0.50, &rng);
      if (!M) {
        fprintf(stderr, "# %s: dfa_random ha restituito NULL\n", impl->name);
        return WORKER_ERROR;
      }

      D = domains_create(n, m);
      if (!D) {
        fprintf(
            stderr, "# %s: domains_create ha restituito NULL\n", impl->name);
        dfa_free(M);
        return WORKER_ERROR;
      }

      ctx = impl->create ? impl->create(M, n) : NULL;
      if (!ctx) {
        unavailable = 1;
        dfa_free(M);
        domains_free(D);
        M = NULL;
        D = NULL;
        break;
      }

      impl->timer_start();
      RegStatus st = impl->filter(ctx, D);
      double dt = impl->timer_end();

      if (st == REG_OK) {
        t_filter += dt;
        break;
      }

      /* L'istanza non è soddisfacibile: libera e genera nuovamente. */
      if (impl->destroy) {
        impl->destroy(ctx);
      }
      ctx = NULL;

      dfa_free(M);
      domains_free(D);
      M = NULL;
      D = NULL;
    }

    if (!ctx) {
      if (M) dfa_free(M);
      if (D) domains_free(D);

      if (unavailable) {
        fprintf(stderr, "# %s: implementazione non disponibile\n", impl->name);
        return WORKER_UNAVAILABLE;
      }

      fprintf(
          stderr,
          "# %s: nessuna istanza valida dopo 100 tentativi "
          "(ripetizione %d)\n",
          impl->name,
          r);
      continue;
    }

    done++;

    /* Simula assignments assegnamenti di variabili scelte a caso. */
    int failed = 0;

    for (int a = 0; a < assignments && !failed; a++) {
      int i = rng_int(&rng, n);

      /* Conta i valori ancora presenti nel dominio di x_i. */
      int cnt = 0;
      for (int j = 0; j < m; j++) {
        cnt += DOM(D, i, j) != 0;
      }

      if (cnt <= 1) {
        continue;
      }

      /* Sceglie uniformemente uno dei valori ancora disponibili. */
      int pick = rng_int(&rng, cnt);
      int keep = -1;

      for (int j = 0; j < m; j++) {
        if (DOM(D, i, j) && pick-- == 0) {
          keep = j;
          break;
        }
      }

      if (keep < 0) {
        fprintf(
            stderr,
            "# %s: impossibile individuare il valore scelto\n",
            impl->name);
        failed = 1;
        break;
      }

      /* Assegnamento: rimuove tutti gli altri valori del dominio. */
      impl->timer_start();

      for (int j = 0; j < m; j++) {
        if (j == keep || !DOM(D, i, j)) {
          continue;
        }

        n_rem++;

        if (impl->remove_value(ctx, D, i, j) == REG_FAIL) {
          failed = 1;
          break;
        }
      }

      t_assign += impl->timer_end();
      n_assign++;
    }

    if (failed) {
      fprintf(
          stderr,
          "# %s: ANOMALIA durante un assegnamento "
          "(ripetizione %d)\n",
          impl->name,
          r);

      if (impl->destroy) {
        impl->destroy(ctx);
      }
      dfa_free(M);
      domains_free(D);
      return WORKER_ANOMALY;
    }

    if (impl->destroy) {
      impl->destroy(ctx);
    }
    dfa_free(M);
    domains_free(D);
  }

  if (!done) {
    fprintf(
        stderr,
        "# %s: nessuna istanza valida, implementazione saltata\n",
        impl->name);
    return WORKER_UNAVAILABLE;
  }

  printf(
      "%s,%d,%d,%d,%d,%.6f,%.4f,%.3f,%.3f\n",
      impl->name,
      n,
      m,
      Q,
      done,
      density,
      1e3 * t_filter / done,
      n_assign ? 1e3 * t_assign / n_assign : 0.0,
      n_rem ? 1e3 * t_assign / n_rem : 0.0);

  fflush(stdout);
  return WORKER_OK;
}

/*
 * Emits a placeholder row when a worker cannot produce a complete result.
 * reps=0 and NaN timings mark the measurements as unavailable; they must
 * not be interpreted as zero execution time.
 */
static void print_failed_csv_row(
    const RegularImpl *impl,
    int n,
    int m,
    int Q,
    double density) {
  printf("%s,%d,%d,%d,0,%.6f,nan,nan,nan\n", impl->name, n, m, Q, density);
  fflush(stdout);
}

static int run_worker(int argc, char **argv) {
  int impl_index;
  int n;
  int m;
  int Q;
  double density;
  int reps;
  int assignments;
  uint64_t seed;

  /*
   * Forma:
   * bench --worker impl_index n m Q density reps assignments seed
   * argc = 10, argv[1] = "--worker".
   */
  if (argc != 10 || !parse_int_arg(argv[2], &impl_index) ||
      !parse_int_arg(argv[3], &n) || !parse_int_arg(argv[4], &m) ||
      !parse_int_arg(argv[5], &Q) || !parse_density_arg(argv[6], &density) ||
      !parse_int_arg(argv[7], &reps) || !parse_int_arg(argv[8], &assignments) ||
      !parse_seed_arg(argv[9], &seed)) {
    fprintf(stderr, "# Argomenti worker non validi\n");
    return WORKER_ERROR;
  }

  if (impl_index < 0 || n <= 0 || m <= 0 || Q <= 0 || reps <= 0 ||
      assignments < 0) {
    fprintf(stderr, "# Parametri worker fuori intervallo\n");
    return WORKER_ERROR;
  }

  int impl_count = 0;
  while (REGULAR_IMPLS[impl_count]) {
    impl_count++;
  }

  if (impl_index >= impl_count) {
    fprintf(stderr, "# Indice implementazione non valido\n");
    return WORKER_ERROR;
  }

  return run_one_impl(impl_index, n, m, Q, density, reps, assignments, seed);
}

int main(int argc, char **argv) {
  /* Modalità worker: esegue una sola implementazione. */
  if (argc > 1 && strcmp(argv[1], "--worker") == 0) {
    return run_worker(argc, argv);
  }

  if (argc > 8) {
    fprintf(
        stderr,
        "Uso: %s [n] [m] [Q] [density] [reps] "
        "[assegnamenti] [seed]\n",
        argv[0]);
    return 1;
  }

  int n = 50;
  int m = 10;
  int Q = 40;
  double density = 0.30;
  int reps = 30;
  int assignments = 20;
  uint64_t seed = 1;

  if ((argc > 1 && !parse_int_arg(argv[1], &n)) ||
      (argc > 2 && !parse_int_arg(argv[2], &m)) ||
      (argc > 3 && !parse_int_arg(argv[3], &Q)) ||
      (argc > 4 && !parse_density_arg(argv[4], &density)) ||
      (argc > 5 && !parse_int_arg(argv[5], &reps)) ||
      (argc > 6 && !parse_int_arg(argv[6], &assignments)) ||
      (argc > 7 && !parse_seed_arg(argv[7], &seed))) {
    fprintf(stderr, "# Uno o più parametri non sono validi\n");
    fprintf(
        stderr,
        "Uso: %s [n] [m] [Q] [density] [reps] "
        "[assegnamenti] [seed]\n",
        argv[0]);
    return 1;
  }

  if (n <= 0 || m <= 0 || Q <= 0 || reps <= 0 || assignments < 0) {
    fprintf(
        stderr,
        "# n, m, Q e reps devono essere positivi; "
        "assegnamenti deve essere non negativo\n");
    return 1;
  }

  /* Una sola intestazione CSV, scritta dal processo principale. */
  printf(
      "impl,n,m,Q,reps,density,filter_ms,"
      "per_assign_ms,per_removal_ms\n");
  fflush(stdout);

  for (int k = 0; REGULAR_IMPLS[k]; k++) {
    const RegularImpl *impl = REGULAR_IMPLS[k];

    char index_s[32];
    char n_s[32];
    char m_s[32];
    char Q_s[32];
    char density_s[64];
    char reps_s[32];
    char assignments_s[32];
    char seed_s[32];

    snprintf(index_s, sizeof(index_s), "%d", k);
    snprintf(n_s, sizeof(n_s), "%d", n);
    snprintf(m_s, sizeof(m_s), "%d", m);
    snprintf(Q_s, sizeof(Q_s), "%d", Q);
    snprintf(density_s, sizeof(density_s), "%.17g", density);
    snprintf(reps_s, sizeof(reps_s), "%d", reps);
    snprintf(assignments_s, sizeof(assignments_s), "%d", assignments);
    snprintf(seed_s, sizeof(seed_s), "%llu", (unsigned long long)seed);

    char *child_argv[] = {
        argv[0],
        "--worker",
        index_s,
        n_s,
        m_s,
        Q_s,
        density_s,
        reps_s,
        assignments_s,
        seed_s,
        NULL};

    pid_t pid = fork();

    if (pid < 0) {
      perror("fork");
      fprintf(
          stderr,
          "# %s: impossibile creare il processo worker; "
          "implementazione saltata\n",
          impl->name);
      print_failed_csv_row(impl, n, m, Q, density);
      continue;
    }

    if (pid == 0) {
      /* Il figlio esegue una nuova istanza del programma. */
      execvp(argv[0], child_argv);
      perror("execvp");
      _exit(127);
    }

    /* Il processo principale attende il worker corrente. */
    int status = 0;
    pid_t waited;

    do {
      waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);

    if (waited < 0) {
      perror("waitpid");
      fprintf(stderr, "# %s: errore durante l'attesa del worker\n", impl->name);
      print_failed_csv_row(impl, n, m, Q, density);
      continue;
    }

    int worker_failed = 0;

    if (WIFEXITED(status)) {
      int code = WEXITSTATUS(status);

      if (code != WORKER_OK) {
        fprintf(
            stderr,
            "# %s: worker terminato con codice %d; "
            "si passa all'implementazione successiva\n",
            impl->name,
            code);
        worker_failed = 1;
      }
    } else if (WIFSIGNALED(status)) {
      fprintf(
          stderr,
          "# %s: worker terminato dal segnale %d; "
          "si passa all'implementazione successiva\n",
          impl->name,
          WTERMSIG(status));
      worker_failed = 1;
    } else {
      fprintf(stderr, "# %s: worker terminato in modo inatteso\n", impl->name);
      worker_failed = 1;
    }

    if (worker_failed) {
      print_failed_csv_row(impl, n, m, Q, density);
    }
  }

  return 0;
}
