# Regular Constraint – Parallel GAC Filtering

Framework for implementing, verifying, and benchmarking Pesant’s algorithm variants for the global **regular** constraint.  
Goal: achieve **Generalized Arc Consistency (GAC)** on a sequence of finite-domain variables constrained to form a word accepted by a DFA, comparing a serial CPU implementation with several parallel GPU (CUDA) versions.

---

## What this repository contains

- **Propagator implementations** behind a single common interface:
  - `regular_serial.c` – incremental CPU version (intrusive lists)
  - `regular_gpu_v0.cu` – first GPU parallelization (frontiers in shared memory)
  - `regular_gpu_v1.cu` – scalable GPU version with distributed frontiers and global-memory overflow
- **Shared data types**:
  - `domains.[ch]` – byte-array domain representation
  - `dfa.[ch]` – DFA transition table (partial automaton)
  - `rng.[ch]` – pseudo-random number generator
- **Correctness tests** (`tests/test_regular.c`) that compare every implementation against a brute-force oracle
- **Benchmarks** (`tests/bench.c`) measuring `filter` and incremental removal times
- **Makefile** handling CPU/GPU compilation and parameterized runs

The code is organized in layers (application → interface → implementations → base types) so that adding a new variant only requires implementing the interface and registering it.

---

## Software architecture

```
tests/test_regular.c   tests/bench.c
         │                      │
         └──────────┬───────────┘
                    ▼
          RegularImpl (regular.h)
          create / filter / remove_value / destroy / timer_*
                    │
          REGULAR_IMPLS[] (regular_impls.c)
          ┌─────────┼─────────┐
          ▼         ▼         ▼
   regular_serial  gpu_v0   gpu_v1
          │         │         │
          └─────────┼─────────┘
                    ▼
          Domains · Dfa · Rng
```

- **Single interface** (`RegularImpl`): a C-style vtable of function pointers.  
  All tests and benchmarks work exclusively against this abstraction.
- **Opaque context** (`Ctx`): each implementation maintains its own state (support graph, counters, boolean tables, etc.).
- **Registration**: available implementations are listed in `REGULAR_IMPLS[]`. An implementation that cannot be created (e.g. no GPU present) returns `NULL` and is skipped.

---

## Requirements

- C compiler (gcc)
- NVIDIA CUDA Toolkit (`nvcc`) and a CUDA-capable GPU
- Make

---

## Building

```bash
# Build everything (CPU + GPU) and place executables in bin/cuda/
make gpu
```

This target enables `USE_CUDA=1`.  
Main executables:

| Executable              | Purpose                |
| ----------------------- | ---------------------- |
| `bin/cuda/test_regular` | Correctness tests      |
| `bin/cuda/bench`        | Performance benchmarks |

---

## Running

### Correctness tests

```bash
make gpu-test
```

For every registered implementation the test suite:

1. Checks the example from Pesant’s paper
2. Runs 3000 random instances (fixed seed) and compares against the brute-force oracle
3. Performs up to 4 incremental removals per instance, verifying that domains stay identical to the oracle

Finally it prints, for each implementation, the number of checks performed and the number of failures.

### Single-configuration benchmark

```bash
make gpu-bench
```

Parameters can be overridden from the command line (`ARG1` … `ARG7`):

| Variable | Meaning                                       | Default |
| -------- | --------------------------------------------- | ------- |
| `ARG1`   | number of variables \(n\)                     | 50      |
| `ARG2`   | alphabet size \(m\)                           | 10      |
| `ARG3`   | number of automaton states \(Q\)              | 40      |
| `ARG4`   | fraction of undefined transitions             | 0.30    |
| `ARG5`   | number of repetitions (satisfiable instances) | 10      |
| `ARG6`   | simulated assignments per instance            | 20      |
| `ARG7`   | random seed                                   | 1       |

Example with larger parameters:

```bash
make gpu-bench \
  ARG1=128 ARG2=64 ARG3=131072 \
  ARG4=0.60 ARG5=10 ARG6=20 ARG7=1
```

### Full experimental dataset benchmark

```bash
make gpu-bench-all
```

Automatically runs all configurations defined in the `BENCH_CONFIGS` variable of the Makefile.  
Common parameters and the output file can be overridden:

```bash
make gpu-bench-all \
  ARG4=0.60 ARG5=10 ARG6=20 ARG7=1 \
  BENCH_OUT=results.csv
```

---

## What the programs return

### `test_regular`

- Textual report per implementation:
  - number of checks performed
  - number of failures (should be 0)
- Non-zero exit code if any discrepancy with the oracle is found

### `bench`

CSV output (one line per implementation):

```
impl,n,m,Q,reps,filter_ms,per_assign_ms,per_removal_ms
```

| Column           | Meaning                                                      |
| ---------------- | ------------------------------------------------------------ |
| `impl`           | implementation name (`regular_serial`, `gpu_v0`, …)          |
| `n,m,Q`          | instance dimensions                                          |
| `reps`           | actual number of satisfiable instances used                  |
| `filter_ms`      | average time for the initial support-graph construction (ms) |
| `per_assign_ms`  | average time for a full simulated assignment (ms)            |
| `per_removal_ms` | average time for a single `remove_value` call (ms)           |

With `gpu-bench-all` the results of all configurations are concatenated into the same CSV file (single header).

---

## Implementation notes

- **GAC** means that every value remaining in a domain has at least one support (an accepting path in the automaton).
- The algorithm builds a layered support graph and maintains it incrementally after each value removal.
- GPU V0 keeps frontiers in shared memory (practical limit ≈ 6 k states on a GTX 970).
- GPU V1 distributes frontiers and handles overflow in global memory, making it the most scalable variant.

---

## Reference

G. Pesant, *A Regular Language Membership Constraint for Finite Sequences of Variables*, CP 2004.
