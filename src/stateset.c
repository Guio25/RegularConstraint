#include "stateset.h"

#include <stdlib.h>

#include "common.h"

void stateset_add(StateSet *s, int q) {
  if (s->len == s->cap) {
    size_t newcap = s->cap == 0 ? 1 : s->cap * 2;

    int *tmp = realloc(s->states, newcap * sizeof *s->states);
    if (tmp == NULL) DIE("allocazione fallita");

    s->states = tmp;
    s->cap = newcap;
  }

  s->states[s->len++] = q;
}

void stateset_free(StateSet *s) {
  free(s->states);
  s->states = NULL;
  s->len = 0;
  s->cap = 0;
}
