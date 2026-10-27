#ifndef STATESET_H
#define STATESET_H
#include <stdbool.h>
#include <stddef.h>

typedef struct {
  int *states; /* Stati effettivamente presenti */
  size_t len;  /* Numero di stati presenti */
  size_t cap;  /* Capacità allocata */
} StateSet;

static void stateset_add(StateSet *s, int q);
static bool stateset_remove(StateSet *s, int q);
static bool stateset_contains(const StateSet *s, int q);
static void stateset_free(StateSet *s);

#endif