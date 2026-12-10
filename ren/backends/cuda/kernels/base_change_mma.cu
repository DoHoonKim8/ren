#include "common.cuh"

// A warp multiplies 16 coefficient rows by the byte columns of one destination
// weight. The contraction index is (source prime, byte of the partial).
// packed_weights incorporates the place value of that input byte before its
// own byte decomposition: W' = (W * 256^input_byte) mod q.
template <typename T, unsigned long long NumSrc, unsigned long long NumDst,
          RenResidueMode Mode>
__global__ void ren_base_change_mma(
    const T *__restrict__ src, T *__restrict__ dst, unsigned long long n,
    const T *__restrict__ primes_src, const T *__restrict__ primes_dst,
    const T *__restrict__ p_inv_src, const T *__restrict__ p_inv_dst,
    const unsigned int *__restrict__ dst_src_indices,
    const T *__restrict__ inv_src,
    const unsigned int *__restrict__ packed_weights,
    const T *__restrict__ prod_r2_scaled) {
  constexpr int bytes = sizeof(T);
  constexpr int words = bytes / 4;
  constexpr int sources_per_tile = 16 / bytes;
  constexpr int tiles = (NumSrc + sources_per_tile - 1) / sources_per_tile;
  static_assert(NumSrc * bytes * 255 * 255 <= 0x7fffffff,
                "a byte dot product must fit in an s32 accumulator");

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int group = lane / 4;
  const int part = lane % 4;
  const unsigned long long first =
      ((unsigned long long)blockIdx.x * (blockDim.x / 32) + warp) * 16;
  if (first >= n)
    return;
  const unsigned long long coeff = first + lane;
  const bool owns_coeff = lane < 16 && coeff < n;

  // Four warps per block. The padded coefficient stride makes the MMA output
  // fragment stores to pairs of byte columns bank-conflict free.
  __shared__ unsigned int scratch[4][8][20];
  auto &rows = scratch[warp];
  unsigned int a[tiles][2];
  double quotient = 0.0;
  for (int tile = 0; tile < tiles; ++tile) {
#pragma unroll
    for (int s = 0; s < sources_per_tile; ++s) {
      const int i = tile * sources_per_tile + s;
      if (lane < 16) {
        T partial = 0;
        if (owns_coeff && i < NumSrc) {
          const T p = __ldg(primes_src + i);
          partial = ren_mont_mul(__ldg(src + i * n + coeff), __ldg(inv_src + i),
                                 p, __ldg(p_inv_src + i));
          quotient += (double)partial / (double)p;
        }
        rows[s * words][lane] = (unsigned int)partial;
        if constexpr (words == 2)
          rows[s * words + 1][lane] = (unsigned int)(partial >> 32);
      }
    }
    __syncwarp();
    a[tile][0] = rows[part][group];
    a[tile][1] = rows[part][group + 8];
    __syncwarp();
  }
  const T correction = (T)ren_residue_correction<Mode>(quotient);

  for (unsigned long long d = 0; d < NumDst; ++d) {
    const unsigned int shared_src = __ldg(dst_src_indices + d);
    if (shared_src != 0xffffffffU) {
      if (owns_coeff)
        dst[d * n + coeff] = __ldg(src + shared_src * n + coeff);
      continue;
    }

    int c[4] = {};
    for (int tile = 0; tile < tiles; ++tile) {
      const int k_word = 4 * tile + part;
      unsigned int b = 0;
      if (k_word < NumSrc * words && group < bytes)
        b = __ldg(packed_weights + (d * NumSrc * words + k_word) * bytes +
                  group);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
                   "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                   : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                   : "r"(a[tile][0]), "r"(a[tile][1]), "r"(b));
    }

    rows[2 * part][group] = c[0];
    rows[2 * part + 1][group] = c[1];
    rows[2 * part][group + 8] = c[2];
    rows[2 * part + 1][group + 8] = c[3];
    __syncwarp();
    if (owns_coeff) {
      using Wide = typename RenWord<T>::wide_t;
      Wide z = 0;
#pragma unroll
      for (int digit = 0; digit < bytes; ++digit)
        z += (Wide)rows[digit][lane] << (8 * digit);

      // Each shifted table weight is < q. Therefore z < NumSrc*bytes*255*q
      // < R*q by the accumulator bound, even for small destination primes.
      const T q = __ldg(primes_dst + d);
      const T pinv = __ldg(p_inv_dst + d);
      const RenMontCtx<T> ctx(q, pinv);
      dst[d * n + coeff] =
          ctx.sub(ctx.redc(z), ctx.mul(correction, __ldg(prod_r2_scaled + d)));
    }
    __syncwarp();
  }
}
