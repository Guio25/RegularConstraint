#ifndef STATESET_H
#define STATESET_H
#include <stddef.h>

typedef struct {
  int *states; /* Stati effettivamente presenti */
  size_t len;  /* Numero di stati presenti */
  size_t cap;  /* Capacità allocata */
} StateSet;

void stateset_add(StateSet *s, int q);
void stateset_free(StateSet *s);

#endif