#include "dfa.h"

Dfa *dfa_create(int nstates, int nsyms) {
  if (nstates <= 0 || nsyms <= 0) DIE("dfa_create: dimensioni non valide");
  Dfa *d = xmalloc(sizeof *d);
  d->nstates = nstates;
  d->nsyms = nsyms;
  d->q0 = 0;
  d->delta = xmalloc((size_t)nstates * nsyms * sizeof(int));
  d->is_final = xcalloc((size_t)nstates, 1);
  for (size_t x = 0; x < (size_t)nstates * nsyms; x++) d->delta[x] = UNDEF;
  return d;
}

void dfa_free(Dfa *d) {
  if (!d) return;
  free(d->delta);
  free(d->is_final);
  free(d);
}

Dfa *dfa_random(int nstates, int nsyms, double p_undef, double p_final,
                Rng *rng) {
  Dfa *d = dfa_create(nstates, nsyms);
  for (int k = 0; k < nstates; k++) {
    for (int j = 0; j < nsyms; j++)
      if (rng_double(rng) >= p_undef) DFA_NEXT(d, k, j) = rng_int(rng, nstates);
    d->is_final[k] = (rng_double(rng) < p_final);
  }
  return d;
}

Dfa *dfa_paper_example1(void) {
  /* aa*bb*aa* + c*   (a=0, b=1, c=2)
   * q0 -a-> q1,  q1 -a-> q1, q1 -b-> q2,  q2 -b-> q2, q2 -a-> q3,  q3 -a-> q3
   * q0 -c-> q4,  q4 -c-> q4          finali: q0 (c* accetta la stringa vuota),
   * q3, q4 */
  Dfa *d = dfa_create(5, 3);
  DFA_NEXT(d, 0, 0) = 1;
  DFA_NEXT(d, 0, 2) = 4;
  DFA_NEXT(d, 1, 0) = 1;
  DFA_NEXT(d, 1, 1) = 2;
  DFA_NEXT(d, 2, 1) = 2;
  DFA_NEXT(d, 2, 0) = 3;
  DFA_NEXT(d, 3, 0) = 3;
  DFA_NEXT(d, 4, 2) = 4;
  d->is_final[0] = d->is_final[3] = d->is_final[4] = 1;
  return d;
}

int dfa_accepts(const Dfa *d, const int *word, int n) {
  int q = d->q0;
  for (int i = 0; i < n; i++) {
    if (word[i] < 0 || word[i] >= d->nsyms) return 0;
    q = DFA_NEXT(d, q, word[i]);
    if (q == UNDEF) return 0;
  }
  return d->is_final[q];
}

int dfa_save(const Dfa *d, const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) return -1;
  fprintf(f, "%d %d %d\n", d->nstates, d->nsyms, d->q0);
  for (int k = 0; k < d->nstates; k++) fprintf(f, "%d ", d->is_final[k]);
  fputc('\n', f);
  for (int k = 0; k < d->nstates; k++) {
    for (int j = 0; j < d->nsyms; j++) fprintf(f, "%d ", DFA_NEXT(d, k, j));
    fputc('\n', f);
  }
  fclose(f);
  return 0;
}

Dfa *dfa_load(const char *path) {
  FILE *f = fopen(path, "r");
  if (!f) return NULL;
  int ns, m, q0;
  if (fscanf(f, "%d %d %d", &ns, &m, &q0) != 3) {
    fclose(f);
    return NULL;
  }
  Dfa *d = dfa_create(ns, m);
  d->q0 = q0;
  for (int k = 0; k < ns; k++) {
    int v;
    if (fscanf(f, "%d", &v) != 1) goto bad;
    d->is_final[k] = (uint8_t)v;
  }
  for (size_t x = 0; x < (size_t)ns * m; x++)
    if (fscanf(f, "%d", &d->delta[x]) != 1) goto bad;
  fclose(f);
  return d;
bad:
  fclose(f);
  dfa_free(d);
  return NULL;
}
