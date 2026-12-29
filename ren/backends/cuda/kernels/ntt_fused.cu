// NVRTC receives this file after ntt.cu in the same translation unit.
#ifndef __CUDACC_RTC__
#include "ntt.cu"
#endif

// Each group of 64 threads completes one or two independent radix-8 rows.
// The shared array is partitioned by digit, with 512 words per digit.
// Within each radix-8 stage a thread overwrites only the values it just read.
template <int Count>
__device__ __forceinline__ void
ren_forward_rows(const unsigned *(&src)[Count], unsigned *shared,
                 const unsigned *roots, unsigned q, unsigned pinv) {
  const int tid = threadIdx.x, tile = blockIdx.y;
  unsigned local[Count][8];
#pragma unroll
  for (int d = 0; d < Count; ++d) {
    unsigned *sh = shared + 512 * (threadIdx.y + d * blockDim.y);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      local[d][j] = src[d] ? src[d][tid + j * 64] : 0;
    ren_ntt_radix8(local[d], roots, 128 + tile, q, pinv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sh[tid + j * 64] = local[d][j];
  }
  __syncthreads();
  const int middle = (tid / 8) * 64 + tid % 8;
#pragma unroll
  for (int d = 0; d < Count; ++d) {
    unsigned *sh = shared + 512 * (threadIdx.y + d * blockDim.y);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      local[d][j] = sh[middle + j * 8];
    ren_ntt_radix8(local[d], roots, 1024 + tile * 8 + tid / 8, q, pinv);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sh[middle + j * 8] = local[d][j];
  }
  __syncthreads();
#pragma unroll
  for (int d = 0; d < Count; ++d) {
    unsigned *sh = shared + 512 * (threadIdx.y + d * blockDim.y);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      local[d][j] = sh[tid * 8 + j];
    ren_ntt_radix8(local[d], roots, 8192 + tile * 64 + tid, q, pinv);
    ren_ntt_store4(sh + tid * 8, local[d][0], local[d][1], local[d][2],
                   local[d][3]);
    ren_ntt_store4(sh + tid * 8 + 4, local[d][4], local[d][5], local[d][6],
                   local[d][7]);
  }
}

__device__ __forceinline__ void ren_inverse_row(unsigned *sh, unsigned *dst,
                                                const unsigned *roots,
                                                unsigned q, unsigned pinv) {
  const int tid = threadIdx.x, tile = blockIdx.y;
  unsigned local[8];
  ren_ntt_load4(sh + tid * 8, local[0], local[1], local[2], local[3]);
  ren_ntt_load4(sh + tid * 8 + 4, local[4], local[5], local[6], local[7]);
  ren_intt_radix8(local, roots, 8192 + tile * 64 + tid, q, pinv);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    sh[tid * 8 + j] = local[j];
  __syncthreads();
  const int middle = (tid / 8) * 64 + tid % 8;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    local[j] = sh[middle + j * 8];
  ren_intt_radix8(local, roots, 1024 + tile * 8 + tid / 8, q, pinv);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    sh[middle + j * 8] = local[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; ++j)
    local[j] = sh[tid + j * 64];
  ren_intt_radix8(local, roots, 128 + tile, q, pinv);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    dst[tid + j * 64] = local[j];
}
