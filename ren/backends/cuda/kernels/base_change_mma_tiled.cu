#include "common.cuh"

// One warp converts 16 coefficients to eight destination primes at a time.
// Successive MMA instructions accumulate the output byte positions in the
// same lanes, so each lane can reconstruct its four residues in registers.
template <typename T, unsigned long long NumSrc, unsigned long long NumDst,
          RenResidueMode Mode>
__global__ void ren_base_change_mma_tiled(
    const T *__restrict__ src, T *__restrict__ dst, unsigned long long n,
    const T *__restrict__ primes_src, const T *__restrict__ primes_dst,
    const T *__restrict__ p_inv_src, const T *__restrict__ p_inv_dst,
    const T *__restrict__ inv_src, const unsigned *__restrict__ weights) {
  static_assert(sizeof(T) == 8 && NumSrc >= 1 && NumSrc <= 3);
  constexpr int tiles = (NumSrc * 8 + 1 + 15) / 16;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int group = lane / 4, part = lane % 4;
  const unsigned long long first =
      ((unsigned long long)blockIdx.x * (blockDim.x / 32) + warp) * 16;
  if (first >= n)
    return;

  unsigned a[tiles][2] = {};
  T partials[NumSrc] = {};
  float estimate = 0;
#pragma unroll
  for (int i = 0; i <= NumSrc; ++i) {
    T partial = 0;
    if (i < NumSrc) {
      const T p = primes_src[i];
      if (lane < 16 && first + lane < n) {
        partial = ren_mont_mul(src[i * n + first + lane], inv_src[i], p,
                               p_inv_src[i]);
        partials[i] = partial;
        estimate += __fdiv_rn((float)partial, (float)p);
      }
    } else {
      // The extra input multiplies -prod(src) in the same Montgomery scale.
      // Each ratio is in [0,1]. Rounding both operands and the division to
      // FP32 costs < 2^-22 absolute per term. For at most three terms, the
      // additions (including the half-unit bias) keep total error < 2^-18.
      // Reproduce the scalar FP64 sum wherever this could affect rounding.
      const float shifted =
          estimate + (Mode == RenResidueMode::Balanced ? 0.5f : 0.0f);
      if (fabsf(shifted - rintf(shifted)) > 0x1p-16f) {
        partial = (T)__float2uint_rd(shifted);
      } else if (lane < 16 && first + lane < n) {
        double quotient = 0;
#pragma unroll
        for (int j = 0; j < NumSrc; ++j)
          quotient += (double)partials[j] / (double)primes_src[j];
        partial = (T)ren_residue_correction<Mode>(quotient);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int owner = group + 8 * half;
      const unsigned lo = __shfl_sync(0xffffffffU, (unsigned)partial, owner);
      const unsigned hi =
          __shfl_sync(0xffffffffU, (unsigned)(partial >> 32), owner);
      if (part / 2 == i % 2)
        a[i / 2][half] = part % 2 ? hi : lo;
    }
  }
  for (int base = 0; base < NumDst; base += 8) {
    unsigned c[8][4] = {};
#pragma unroll
    for (int digit = 0; digit < 8; ++digit) {
#pragma unroll
      for (int tile = 0; tile < tiles; ++tile) {
        const unsigned b =
            weights[(((base / 8 * tiles + tile) * 8 + digit) * 32) + lane];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+r"(c[digit][0]), "+r"(c[digit][1]), "+r"(c[digit][2]),
                       "+r"(c[digit][3])
                     : "r"(a[tile][0]), "r"(a[tile][1]), "r"(b));
      }
    }
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const int d = base + 2 * part + col;
      if (d >= NumDst)
        continue;
      const RenMontCtx<T> ctx(primes_dst[d], p_inv_dst[d]);
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const auto coeff = first + group + row * 8;
        if (coeff >= n)
          continue;
        const int fragment = row * 2 + col;
        // (24 * 255^2 + 3 * 255) * 257 fits in each 32-bit pair.
        unsigned pairs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          pairs[j] = c[2 * j][fragment] + (c[2 * j + 1][fragment] << 8);
        const T even = (T)pairs[0] | ((T)pairs[2] << 32);
        const T odd = (T)pairs[1] | ((T)pairs[3] << 32);
        // Each byte weight is < q, so z < (24*255+3)*q < R*q.
        dst[d * n + coeff] =
            ctx.redc((unsigned __int128)even + ((unsigned __int128)odd << 16));
      }
    }
  }
}
