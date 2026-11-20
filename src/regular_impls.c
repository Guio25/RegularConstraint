/* regular_impls.c - registro delle implementazioni.
 * Per aggiungerne una (es. GPU): dichiarare l'extern e inserirla nell'array. */
#include "regular.h"

extern const RegularImpl regular_serial;
#ifdef USE_CUDA
extern const RegularImpl regular_gpu_v0;
extern const RegularImpl regular_gpu_v1;
#endif

const RegularImpl *const REGULAR_IMPLS[] = {
    &regular_serial,
#ifdef USE_CUDA
    &regular_gpu_v0,
    &regular_gpu_v1,
#endif
    NULL};
