/* regular_impls.c - registro delle implementazioni.
 * Per aggiungerne una (es. GPU): dichiarare l'extern e inserirla nell'array. */
#include "regular.h"

extern const RegularImpl regular_recompute;
extern const RegularImpl regular_incremental;
/* extern const RegularImpl regular_gpu_v0;   <-- futuro, sotto #ifdef USE_CUDA
 */

const RegularImpl *const REGULAR_IMPLS[] = {&regular_recompute,
                                            &regular_incremental, NULL};
