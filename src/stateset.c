#include "stateset.h"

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

static bool stateset_remove(StateSet *s, int q) {
  for (size_t i = 0; i < s->len; ++i) {
    if (s->states[i] == q) {
      s->states[i] = s->states[s->len - 1];
      --s->len;
      return true;
    }
  }

  return false;
}

static bool stateset_contains(const StateSet *s, int q) {
  for (size_t i = 0; i < s->len; ++i) {
    if (s->states[i] == q) return true;
  }

  return false;
}

static void stateset_free(StateSet *s) {
  free(s->states);
  s->states = NULL;
  s->len = 0;
  s->cap = 0;
}
