# RegularConstraint — vincolo `regular(x, M)` (Pesant, CP'04): CPU + CUDA

Implementazione in C11 e CUDA del propagatore incrementale per il vincolo globale `regular(x, M)` (Generalized Arc Consistency - GAC), con confronto tra una versione seriale su CPU e due varianti parallele su GPU.

## Struttura del progetto

```text
include/
  common.h             DIE(), xmalloc/xcalloc, UNDEF e utilità generali
  rng.h                xorshift64* riproducibile (stesso seed => stesse istanze)
  timing.h             timer ad alta risoluzione lato CPU
  dfa.h                rappresentazione dell'automa (delta piatta [Q*m], is_final, generatori)
  domains.h            domini densi: d[i*m + j] (1 byte per valore)
  stateset.h           insiemi di stati usati dall'implementazione CPU
  regular.h            interfaccia comune RegularImpl, RegStatus e oracolo brute_filter
  cuda_utils.cuh       macro CUDA_CHECK e utilità di gestione errori GPU
  gpu_timer.cuh        misurazione dei tempi GPU tramite cudaEvent
  regular_common.cuh   strutture dati e funzioni device condivise tra i kernel CUDA
  freepages.cuh        gestione del pool di pagine in memoria globale per GPU V1

src/
  common.c, rng.c, dfa.c, domains.c, stateset.c
  brute.c              oracolo a forza bruta per la verifica su istanze piccole
  regular_serial.c     implementazione CPU incrementale (liste doppiamente concatenate)
  regular_impls.c      registro delle implementazioni attive (CPU e, con USE_CUDA, GPU)
  gpu/
    gpu_timer.cu       implementazione timer CUDA
    freepages.cu       allocazione e gestione del pool di overflow in VRAM
    regular_gpu_v0.cu  GPU V0: filtro parallelo + propagazione con frontiere in shared memory
    regular_gpu_v1.cu  GPU V1: rimozione parallela con paginazione delle frontiere in global memory

tests/
  test_regular.c       suite di correttezza: confronta bit a bit ogni impl con l'oracolo
  bench.c              benchmark CSV con isolamento per processo (fork/execvp)