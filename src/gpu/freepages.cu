
#include "freepages.cuh"

// Inizializza entrambe le FreePagesManager: forward (blockIdx.y = 0) & backward
// (blockIdx.y = 1)
__global__ void free_pages_pool_init_kernel(
    FreePagesManager *__restrict__ manager,
    size_t *__restrict__ free_ids,
    size_t capacity) {
  uint32_t dir = blockIdx.y;
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = gridDim.x * blockDim.x;

  size_t *base = free_ids + dir * capacity;

  for (size_t i = tid; i < capacity; i += stride) {
    base[i] = i;
  }

  if (tid == 0) {
    FreePagesManager *s = &manager[dir];
    s->len = capacity;
    s->cap = capacity;
    s->lock = 0;
  }
}

void free_pages_pool_create(FreePagesPool *storage, size_t capacity, int B) {
  if (storage == NULL || capacity == 0) {
    CUDA_CHECK(cudaErrorInvalidValue);
  }

  if (B <= 0) {
    CUDA_CHECK(cudaErrorInvalidValue);
  }

  storage->d_block_memory = NULL;
  storage->d_managers = NULL;
  storage->d_free_page_ids = NULL;

  size_t sz_manager = 0;
  size_t sz_free_ids = 0;
  checked_mul_size(2, sizeof(FreePagesManager), &sz_manager);

  if (capacity > 0) {
    if (capacity > SIZE_MAX / 2) {
      CUDA_CHECK(cudaErrorInvalidValue);
    }
    checked_mul_size(2 * capacity, sizeof(size_t), &sz_free_ids);
  }

  size_t off_manager = 0;
  size_t off_free_ids = 0;
  size_t offset = 0;

  reserve_region(&offset, sz_manager, GPU_ALIGNMENT, &off_manager);
  if (capacity > 0)
    reserve_region(&offset, sz_free_ids, GPU_ALIGNMENT, &off_free_ids);

  void *d_block_memory = NULL;
  CUDA_CHECK(cudaMalloc(&d_block_memory, offset));
  CUDA_CHECK(cudaMemset(d_block_memory, 0x00, offset));
  storage->d_block_memory = d_block_memory;

  char *base = (char *)d_block_memory;
  storage->d_managers = (FreePagesManager *)(base + off_manager);
  if (capacity > 0) storage->d_free_page_ids = (size_t *)(base + off_free_ids);

  if (capacity == 0) return;

  const uint32_t threads = 256;
  size_t raw_blocks_x = 1 + (capacity - 1) / threads;
  if (B > 0 && raw_blocks_x > (uint32_t)B) raw_blocks_x = (size_t)B;

  uint32_t blocks_x = (uint32_t)raw_blocks_x;
  dim3 grid(blocks_x, 2);
  free_pages_pool_init_kernel<<<grid, threads>>>(
      storage->d_managers, storage->d_free_page_ids, capacity);

  CUDA_CHECK(cudaGetLastError());
}

void free_pages_pool_destroy(FreePagesPool *storage) {
  if (storage == NULL) return;

  if (storage->d_block_memory != NULL) {
    CUDA_CHECK(cudaFree(storage->d_block_memory));
  }

  storage->d_block_memory = NULL;
  storage->d_managers = NULL;
  storage->d_free_page_ids = NULL;
}