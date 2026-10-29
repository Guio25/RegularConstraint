#include "stateset.h"

#include <stdint.h>
#include <stdlib.h>

#include "common.h"

void stateset_add(StateSet *s, int q) {
  if (s->len == SIZE_MAX) DIE("troppi stati");

  void *data = s->states;

  if (!array_reserve(&data, &s->cap, s->len + 1, sizeof *s->states))
    DIE("allocazione fallita");

  s->states = data;
  s->states[s->len++] = q;
}
void stateset_free(StateSet *s) {
  free(s->states);
  s->states = NULL;
  s->len = 0;
  s->cap = 0;
}
