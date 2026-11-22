/* test_regular.c - correttezza: ogni implementazione deve coincidere con
 * l'oracolo. La GAC ha un unico risultato, quindi il confronto e' bit a bit sui
 * domini. */
#include <string.h>

#include "regular.h"

static int failures = 0, checks = 0;

#if defined(TEST_DEBUG) && TEST_DEBUG
#define CHECK(cond, ...)              \
  do {                                \
    checks++;                         \
    if (!(cond)) {                    \
      failures++;                     \
      printf("  FAIL: " __VA_ARGS__); \
      printf("\n");                   \
    }                                 \
  } while (0)
#define DBG_PRINTF(...)  \
  do {                   \
    printf(__VA_ARGS__); \
    fflush(stdout);      \
  } while (0)
#else
#define CHECK(cond, ...) \
  do {                   \
    checks++;            \
    if (!(cond)) {       \
      failures++;        \
    }                    \
  } while (0)
#define DBG_PRINTF(...) ((void)0)
#endif

static void test_paper_example(void) {
  printf("[test] esempio 1 del paper\n");
  Dfa *M = dfa_paper_example1();
  int ok1[] = {0, 0, 1, 1, 0},
      ok2[] = {2, 2, 2, 2, 2}; /* <a,a,b,b,a>, <c,c,c,c,c> */
  int ko1[] = {0, 1, 1, 1, 2},
      ko2[] = {0, 0, 1, 1, 1}; /* <a,b,b,b,c>, <a,a,b,b,b> */
  CHECK(dfa_accepts(M, ok1, 5), "aabba deve essere accettata");
  CHECK(dfa_accepts(M, ok2, 5), "ccccc deve essere accettata");
  CHECK(!dfa_accepts(M, ko1, 5), "abbbc deve essere rifiutata");
  CHECK(!dfa_accepts(M, ko2, 5), "aabbb deve essere rifiutata");
  dfa_free(M);
}

static void test_impl_random(const RegularImpl *impl, int trials) {
  printf(
      "[test] %s: %d istanze casuali (filter + remove_value)\n",
      impl->name,
      trials);
  Rng rng;
  rng_seed(&rng, 12345);
  for (int t = 0; t < trials; t++) {
    int Q = 1 + rng_int(&rng, 6), m = 2 + rng_int(&rng, 3),
        n = 1 + rng_int(&rng, 6);
    Dfa *M = dfa_random(Q, m, 0.3, 0.5, &rng);
    Domains *D = domains_create(n, m);
    DBG_PRINTF("[trial %d]: n=%d m=%d\n", t, n, m);
    domains_randomize(D, &rng, 0.75);

    void *ctx = impl->create(M, n);
    Domains *got = domains_clone(D), *want = domains_clone(D);
    DBG_PRINTF("[trial %d] prima di filter\n", t);
    RegStatus sg = impl->filter(ctx, got), sw = brute_filter(M, want);
    DBG_PRINTF(
        "[trial %d] dopo filter: vincolo soddisfacibile? %s=%d oracolo=%d\n",
        t,
        impl->name,
        sg,
        sw);
    CHECK(
        sg == sw,
        "trial %d: stato diverso (%s=%d, oracolo=%d)",
        t,
        impl->name,
        sg,
        sw);
    if (sg == REG_OK && sw == REG_OK) {
      CHECK(
          domains_equal(got, want), "trial %d: domini diversi dopo filter", t);

      /* rimuove valori a caso uno alla volta e ricontrolla ogni volta */
      for (int step = 0; step < 4 && sw == REG_OK; step++) {
        int i = rng_int(&rng, n), j = rng_int(&rng, m);
        if (!DOM(got, i, j)) continue;
        DBG_PRINTF("[trial %d step %d] remove(%d,%d)\n", t, step, i, j);
        sg = impl->remove_value(ctx, got, i, j);
        DOM(want, i, j) = 0;
        sw = brute_filter(M, want);
        CHECK(
            sg == sw,
            "trial %d step %d: soddisfacibilità del vincolo non coincidente",
            t,
            step);
        if (sg == REG_OK && sw == REG_OK)
          CHECK(
              domains_equal(got, want),
              "trial %d step %d: domini diversi",
              t,
              step);
      }
    }
    impl->destroy(ctx);
    domains_free(got);
    domains_free(want);
    domains_free(D);
    dfa_free(M);
  }
}

int main(void) {
  test_paper_example();
  int total_failures = 0;
  for (int k = 0; REGULAR_IMPLS[k]; k++) {
    const RegularImpl *impl = REGULAR_IMPLS[k];
    Dfa *tmp = dfa_paper_example1();
    void *probe = impl->create ? impl->create(tmp, 5) : NULL;
    if (probe) impl->destroy(probe);
    dfa_free(tmp);
    if (!probe) {
      printf("[skip] %s: non implementata\n", impl->name);
      continue;
    }
    checks = 0;
    failures = 0;
    test_impl_random(impl, 3000);
    printf("\n%s: %d controlli, %d falliti\n", impl->name, checks, failures);
    total_failures += failures;
  }
  return total_failures ? 1 : 0;
}