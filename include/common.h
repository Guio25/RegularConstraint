/* common.h - tipi base, macro di utilita', gestione errori.
 * Tutti gli header hanno guardie extern "C": i file .cu della parte GPU
 * potranno includerli senza problemi. */
#ifndef COMMON_H
#define COMMON_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UNDEF (-1) /* transizione non definita in delta */

/* Termina con messaggio (file:riga). Uso: DIE("errore %d", x); */
#define DIE(...)                                    \
  do {                                              \
    fprintf(stderr, "%s:%d: ", __FILE__, __LINE__); \
    fprintf(stderr, __VA_ARGS__);                   \
    fputc('\n', stderr);                            \
    exit(EXIT_FAILURE);                             \
  } while (0)

void *xmalloc(size_t bytes);
void *xcalloc(size_t count, size_t size);
void *realloc(void *ptr, size_t bytes);
bool checked_mul_size(size_t a, size_t b, size_t *result);
bool array_reserve(void **data, size_t *cap, size_t needed, size_t elem_size);
bool reserve_region(size_t *offset, size_t bytes, size_t alignment,
                    size_t *start);
#ifdef __cplusplus
}
#endif
#endif /* COMMON_H */
