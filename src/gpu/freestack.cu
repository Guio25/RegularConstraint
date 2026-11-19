
#include "common.h"
#include "cuda_utils.cuh"
#include "freestack.cuh"

// Inizializza entrambe le FreeStack: forward (blockIdx.y = 0) & backward
// (blockIdx.y = 1)
__global__ void freestack_init_kernel(
    FreeStack *__restrict__ stacks,
    uint32_t *__restrict__ free_ids,
    uint32_t capacity) {
  uint32_t dir = blockIdx.y;
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;

  uint32_t *base = free_ids + (size_t)dir * capacity;

  for (uint32_t i = tid; i < capacity; i += stride) {
    base[i] = i;
  }

  if (tid == 0) {
    FreeStack *s = &stacks[dir];
    s->len = capacity;
    s->cap = capacity;
    s->lock = 0;
  }
}

void freestack_create(FreeStackStorage *storage, uint32_t capacity, int B) {
  if (storage == NULL || capacity == 0) {
    CUDA_CHECK(cudaErrorInvalidValue);
  }

  storage->d_stacks = NULL;
  storage->d_free_page_ids = NULL;
  storage->cap = 0;

  if ((size_t)capacity > SIZE_MAX / (2 * sizeof(uint32_t))) {
    CUDA_CHECK(cudaErrorInvalidValue);
  }

  size_t sz_stacks = 0;
  size_t sz_free_ids = 0;
  checked_mul_size(2, sizeof(FreeStack), &sz_stacks);
  checked_mul_size((size_t)2 * capacity, sizeof(uint32_t), &sz_free_ids);

  size_t off_stacks = 0;
  size_t off_free_ids = 0;
  size_t offset = 0;

  reserve_region(&offset, sz_stacks, GPU_ALIGNMENT, &off_stacks);
  reserve_region(&offset, sz_free_ids, GPU_ALIGNMENT, &off_free_ids);

  void *d_block_memory = NULL;
  CUDA_CHECK(cudaMalloc(&d_block_memory, offset));
  CUDA_CHECK(cudaMemset(d_block_memory, 0x00, offset));

  char *base = (char *)d_block_memory;
  storage->d_stacks = (FreeStack *)(base + off_stacks);
  storage->d_free_page_ids = (uint32_t *)(base + off_free_ids);
  storage->cap = capacity;

  const uint32_t threads = 256;
  uint32_t blocks_x = (capacity + threads - 1) / threads;
  if (B > 0 && blocks_x > (uint32_t)B) blocks_x = (uint32_t)B;

  dim3 grid(blocks_x, 2);
  freestack_init_kernel<<<grid, threads>>>(
      storage->d_stacks, storage->d_free_page_ids, capacity);

  CUDA_CHECK(cudaGetLastError());
}

void freestack_destroy(FreeStackStorage *storage) {
  if (storage == NULL) return;

  if (storage->d_free_page_ids != NULL)
    CUDA_CHECK(cudaFree(storage->d_free_page_ids));

  if (storage->d_stacks != NULL) CUDA_CHECK(cudaFree(storage->d_stacks));

  storage->d_stacks = NULL;
  storage->d_free_page_ids = NULL;
  storage->cap = 0;
}