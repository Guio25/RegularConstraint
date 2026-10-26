# regular-gpu — vincolo `regular(x, M)` (Pesant, CP'04): CPU seriale + GPU CUDA

## Struttura

```
include/   header (tutti con guardie extern "C": includibili da .cu)
  common.h     DIE(), xmalloc/xcalloc, UNDEF
  rng.h        xorshift64*, riproducibile (stesso seed => stessa istanza su CPU e GPU)
  timing.h     now_sec() (CPU); per la GPU si useranno cudaEvent
  dfa.h        automa: delta piatta [nstates*nsyms], is_final, generatori, save/load
  domains.h    domini densi: d[i*m + j] (1 byte per valore)
  regular.h    INTERFACCIA COMUNE RegularImpl + RegStatus + brute_filter
src/
  common.c rng.c dfa.c domains.c
  brute.c               oracolo a forza bruta (solo istanze minuscole)
  regular_recompute.c   CPU di riferimento: GAC da zero, array densi (funzionante)
  regular_incremental.c TODO: Alg. 1-4 del paper (create() -> NULL finche' non c'e')
  regular_impls.c       registro delle implementazioni
tests/
  test_regular.c        confronto di ogni impl con l'oracolo (bit a bit)
  bench.c               benchmark CSV su automi casuali (30% undef, 50% finali)
```

## Comandi

```
make                # compila bin/test_regular e bin/bench
make test           # correttezza (deve finire con "0 falliti")
make SAN=1          # ricompila con AddressSanitizer + UBSan (poi ./bin/test_regular)
make bench          # n=50 m=10 Q=40, 30 run, 20 rimozioni
./bin/bench n m Q reps removals seed
make clean
```

## Convenzioni (da non rompere: servono alla GPU)

- Variabili `i in [0,n)`, valori `j in [0,m)`, stati `k in [0,Q)`, tutti 0-based.
- `delta[k*m + j]`: il simbolo varia piu' in fretta. `UNDEF = -1`.
- Domini: `DOM(D,i,j)`. Layer degli stati: 0..n (N_0 = {q0}).
- `filter()` e `remove_value()` lasciano il dominio in forma GAC. La GAC e' unica,
  quindi ogni implementazione deve dare domini **identici** all'oracolo.
- `REG_FAIL` = qualche dominio vuoto (il vincolo non e' soddisfacibile).

## Aggiungere una implementazione (es. GPU V0)

1. Creare `src/gpu/regular_gpu_v0.cu` con `extern "C" const RegularImpl regular_gpu_v0 = {...};`
   (il contesto `create()` alloca buffer device; `filter()` copia dom H->D, lancia i kernel,
   copia D->H).
2. In `regular_impls.c` aggiungere `extern` e inserirla nell'array (sotto `#ifdef USE_CUDA`).
3. Nel Makefile aggiungere la regola `nvcc` e `-DUSE_CUDA` (target `make gpu`).
4. `make test` la verifica automaticamente contro l'oracolo: nessun test da riscrivere.

## Stato e TODO

- [x] CPU ricalcolo + oracolo + test + bench
- [ ] CPU incrementale (Alg. 2-4) -> `regular_incremental.c`
- [ ] GPU V0 (un kernel per layer), V2 (kernel fuso), V3 (warp + bitmask), batch/stream
- [ ] Esperimenti: variare n, m, Q ben oltre il paper; con/senza trasferimenti H<->D
