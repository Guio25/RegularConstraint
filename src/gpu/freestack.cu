
#include "cuda_utils.cuh"
#include "freestack.cuh"

// Inizializza entrambe le FreeStack: forward & backward

__global__ void freestack_init_kernel(
    FreeStack *stacks,
    uint32_t *free_ids,
    uint32_t capacity,
    int B) {
  int dir = blockIdx.x / B;
  int local_block = blockIdx.x % B;
  FreeStack *s = &stacks[dir];

  uint32_t *base = free_ids + (size_t)dir * capacity;
  size_t tid = (size_t)local_block * blockDim.x + threadIdx.x;
  size_t stride = (size_t)B * blockDim.x;

  // Inizializza gli indici liberi.
  for (size_t i = tid; i < capacity; i += stride) {
    base[i] = (uint32_t)i;
  }

  // Inizializza il descrittore.
  if (local_block == 0 && threadIdx.x == 0) {
    s->len = capacity;
    s->cap = capacity;
    s->lock = 0;
  }
}

// Creazione delle due FreeStack.
void freestack_create(FreeStackStorage *storage, uint32_t capacity, int B) {
  if (storage == NULL) CUDA_CHECK(cudaErrorInvalidValue);

  storage->d_stacks = NULL;
  storage->d_free_ids = NULL;
  storage->cap = 0;

  // Controllo overflow della dimensione in byte.
  if ((size_t)capacity > SIZE_MAX / (2 * sizeof(uint32_t)) || capacity < 0) {
    CUDA_CHECK(cudaErrorInvalidValue);
  }

  CUDA_CHECK(cudaMalloc((void **)&storage->d_stacks, 2 * sizeof(FreeStack)));

  // Unica allocazione per entrambi gli array.
  size_t bytes = 2 * capacity * sizeof(uint32_t);
  CUDA_CHECK(cudaMalloc((void **)&storage->d_free_ids, bytes));

  storage->cap = capacity;

  // Inizializzazione sul device.
  freestack_init_kernel<<<2 * B, 1024>>>(
      storage->d_stacks, storage->d_free_ids, capacity, B);

  CUDA_CHECK(cudaGetLastError());
}

// Deallocazione.

void freestack_destroy(FreeStackStorage *storage) {
  if (storage == NULL) return;

  if (storage->d_free_ids != NULL) CUDA_CHECK(cudaFree(storage->d_free_ids));

  if (storage->d_stacks != NULL) CUDA_CHECK(cudaFree(storage->d_stacks));

  storage->d_stacks = NULL;
  storage->d_free_ids = NULL;
  storage->cap = 0;
}