/* regular_impls.c - registro delle implementazioni.
 * Per aggiungerne una (es. GPU): dichiarare l'extern e inserirla nell'array. */
#include "regular.h"

extern const RegularImpl regular_recompute;
extern const RegularImpl regular_incremental;
#ifdef USE_CUDA
extern const RegularImpl regular_gpu_v0;
#endif

const RegularImpl *const REGULAR_IMPLS[] = {
    &regular_recompute,
    &regular_incremental,
#ifdef USE_CUDA
    &regular_gpu_v0,
#endif
    NULL};
