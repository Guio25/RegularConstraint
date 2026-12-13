# RegularConstraint — vincolo `regular(x, M)` (Pesant, CP'04): CPU + CUDA

Implementazione in C11 e CUDA del propagatore incrementale per il vincolo globale `regular(x, M)` (*Generalized Arc Consistency* - GAC), con confronto tra una versione seriale su CPU e due varianti parallele su GPU.

## Struttura del progetto

```text
Makefile               regole di compilazione CPU / CUDA, test e benchmark

include/
  common.h             DIE(), xmalloc/xcalloc, UNDEF e utilità generali
  rng.h                generatore xorshift64* riproducibile (stesso seed => stesse istanze)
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
```

## Compilazione e test

### Solo CPU
```bash
make                # compila bin/test_regular e bin/bench
make test           # esegue i test di correttezza ("0 falliti")
make test-debug     # esegue i test con output dettagliato (TEST_DEBUG=1)
make SAN=1          # compila CPU con AddressSanitizer + UBSan
```

### CPU + GPU (CUDA)
```bash
make gpu            # compila bin/cuda/test_regular e bin/cuda/bench (USE_CUDA=1)
make gpu-test       # esegue i test di correttezza anche sulle implementazioni GPU
make gpu-test-debug # esegue i test GPU con output dettagliato
```

### Pulizia
```bash
make clean          # rimuove build/ e bin/
```

## Benchmark

Il programma `bench` esegue ogni implementazione in un processo figlio separato (`fork`/`execvp`): in questo modo un eventuale errore (es. superamento della shared memory su `regular_gpu_v0` o *Out-Of-Memory* su `regular_serial`) non interrompe il benchmark delle implementazioni successive.

### Singola configurazione
I parametri sono configurabili tramite le variabili `ARG1`–`ARG7`:

| Variabile | Parametro | Descrizione | Default |
| :--- | :--- | :--- | :---: |
| `ARG1` | `n` | Numero di variabili | `50` |
| `ARG2` | `m` | Dimensione iniziale dei domini | `10` |
| `ARG3` | `Q` | Numero di stati dell'automa | `40` |
| `ARG4` | `density` | Frazione di transizioni `UNDEF` nell'automa (`[0.0, 1.0]`) | `0.30` |
| `ARG5` | `reps` | Numero di ripetizioni (istanze soddisfacibili) | `10` |
| `ARG6` | `assegnamenti` | Numero di assegnamenti simulati per istanza (`K`) | `20` |
| `ARG7` | `seed` | Seme del generatore pseudocasuale | `1` |

Esempi di esecuzione:
```bash
make bench          # benchmark CPU con i parametri di default
make gpu-bench      # benchmark CPU + GPU con i parametri di default

make gpu-bench ARG1=128 ARG2=64 ARG3=6000 ARG4=0.50 ARG5=10 ARG6=20 ARG7=1
```

### Intera suite sperimentale (`BENCH_CONFIGS`)
Per eseguire in sequenza tutte le configurazioni `(n, m, Q)` definite nella variabile `BENCH_CONFIGS` del `Makefile` e salvare i risultati in un unico file CSV:

```bash
make bench-all                                      # suite solo CPU
make gpu-bench-all                                  # suite completa CPU + GPU
make gpu-bench-all ARG4=0.50 BENCH_OUT=risultati.csv
```

### Formato dell'output CSV
```text
impl,n,m,Q,reps,density,filter_ms,per_assign_us,per_removal_us
```
* **`filter_ms`**: tempo medio (in ms) del filtraggio iniziale (`filter()`) su domini pieni.
* **`per_assign_us`**: tempo medio (in µs) per simulare un intero assegnamento (rimozione degli altri valori presenti nel dominio).
* **`per_removal_us`**: tempo medio (in µs) per singola chiamata a `remove_value()`.

## Note architetturali e limiti noti

* **Convenzioni:** indici 0-based per variabili $i \in [0, n)$, valori $j \in [0, m)$ e stati $k \in [0, Q)$; tabella di transizione linearizzata come `delta[k * m + j]` con `UNDEF = -1`.
* **`regular_gpu_v0` (limite Shared Memory):** alloca entrambe le frontiere in shared memory ($8Q\text{ byte}$ per blocco). Su GPU con $48\text{ KB}$ di shared memory per blocco (es. architettura Maxwell / GTX 970), la configurazione massima supportata è $Q \le 6140$.
* **`regular_gpu_v1` (paginazione in Global Memory):** mantiene in shared memory la porzione che rientra nella capacità del blocco e riversa l'eccedenza su un pool di pagine in memoria globale (`freepages.cu`), permettendo di scalare fino ad automi con $Q \ge 131\,072$ stati.
* **`regular_serial` (compromesso tempo/memoria):** utilizza strutture `Arc` con liste doppiamente concatenate intrusive ($56\text{ byte}$ per arco su sistemi a 64 bit), privilegiando la velocità delle rimozioni locali in $O(1)$ ma richiedendo diversi gigabyte di RAM su istanze molto grandi.