#include "common.cuh"

// Each warp converts 16 coefficients to eight destination primes. The four
// output byte positions occupy consecutive MMA instructions, so each lane can
// reconstruct its four residues without exchanging accumulator fragments.
template <typename T, unsigned long long NumSrc, unsigned long long NumDst,
          RenResidueMode Mode, int SharedStart>
__global__ void ren_base_change_mma_u32(
    const T *__restrict__ src, T *__restrict__ dst, unsigned long long n,
    const T *__restrict__ primes_src, const T *__restrict__ primes_dst,
    const T *__restrict__ p_inv_src, const T *__restrict__ p_inv_dst,
    const T *__restrict__ inv_src, const unsigned *__restrict__ weights) {
  static_assert(sizeof(T) == 4 && NumSrc >= 1 && NumSrc <= 47);
  static_assert(SharedStart < 0 || SharedStart + NumSrc <= NumDst);
  constexpr auto lifted = SharedStart < 0 ? NumDst : NumDst - NumSrc;
  constexpr int tiles = (4 * NumSrc + 1 + 15) / 16;
  constexpr float rounding_guard = NumSrc <= 12 ? 0x1p-15f : 0x1p-12f;
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const unsigned group = lane / 4, part = lane % 4;
  const auto first =
      ((unsigned long long)blockIdx.x * (blockDim.x / 32) + warp) * 16;
  if (first >= n)
    return;

  // Four lanes own one coefficient and normalize four source primes at a time.
  // This is the MMA A-register layout, so the partials need no transpose.
  unsigned a[tiles][2] = {};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const auto coeff = first + group + half * 8;
    float estimate = 0;
#pragma unroll
    for (int tile = 0; tile < (NumSrc + 3) / 4; ++tile) {
      const unsigned i = tile * 4 + part;
      if (i < NumSrc && coeff < n) {
        const T p = primes_src[i];
        const T value = src[i * n + coeff];
        if constexpr (SharedStart >= 0)
          dst[(SharedStart + i) * n + coeff] = value;
        a[tile][half] = ren_mont_mul(value, inv_src[i], p, p_inv_src[i]);
        estimate += __fdividef((float)a[tile][half], (float)p);
      }
    }
    estimate += __shfl_xor_sync(0xffffffffU, estimate, 1);
    estimate += __shfl_xor_sync(0xffffffffU, estimate, 2);
    const float shifted =
        estimate + (Mode == RenResidueMode::Balanced ? 0.5f : 0.f);
    unsigned correction = __float2uint_rd(shifted);
    // FP32 input rounding and the approximate divide contribute less than
    // 2^-21 per ratio in [0,1]. Each lane adds at most ceil(K/4) ratios.
    // Including both shuffle additions and the bias, the absolute error is
    // below 2^-15 for K <= 12 and below 2^-12 for K <= 47.
    // At a rounding boundary sum the FP64 ratios in the scalar source order.
    if (__any_sync(0xffffffffU,
                   fabsf(shifted - rintf(shifted)) <= rounding_guard)) {
      double quotient = 0;
#pragma unroll
      for (int tile = 0; tile < (NumSrc + 3) / 4; ++tile) {
        const unsigned i = tile * 4 + part;
        const double ratio =
            i < NumSrc ? (double)a[tile][half] / (double)primes_src[i] : 0.0;
#pragma unroll
        for (int j = 0; j < 4 && tile * 4 + j < NumSrc; ++j)
          quotient += __shfl_sync(0xffffffffU, ratio, (lane & ~3u) + j);
      }
      correction = (T)ren_residue_correction<Mode>(quotient);
    }
    if (part == NumSrc % 4)
      a[NumSrc / 4][half] = correction;
  }

  for (unsigned base = 0; base < lifted; base += 8) {
    unsigned c[4][4] = {};
#pragma unroll
    for (int digit = 0; digit < 4; ++digit) {
      const auto *b = weights + ((base / 8 * tiles * 4 + digit) * 32) + lane;
#pragma unroll
      for (int tile = 0; tile < tiles / 2 * 2; tile += 2) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[digit][0]), "+r"(c[digit][1]), "+r"(c[digit][2]),
                       "+r"(c[digit][3])
                     : "r"(a[tile][0]), "r"(a[tile][1]), "r"(a[tile + 1][0]),
                       "r"(a[tile + 1][1]), "r"(b[tile * 4 * 32]),
                       "r"(b[(tile + 1) * 4 * 32]));
      }
      if constexpr (tiles % 2) {
        constexpr int tail = tiles - 1;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+r"(c[digit][0]), "+r"(c[digit][1]), "+r"(c[digit][2]),
                       "+r"(c[digit][3])
                     : "r"(a[tail][0]), "r"(a[tail][1]), "r"(b[tail * 4 * 32]));
      }
    }

#pragma unroll
    for (int col = 0; col < 2; ++col) {
      unsigned d = base + 2 * part + col;
      if (d >= lifted)
        continue;
      if constexpr (SharedStart >= 0)
        if (d >= SharedStart)
          d += NumSrc;
      const RenMontCtx<T> ctx(primes_dst[d], p_inv_dst[d]);
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const auto coeff = first + group + row * 8;
        if (coeff >= n)
          continue;
        const int fragment = row * 2 + col;
        // Each byte pair is at most (4*K*255^2 + K*255)*257 < 2^32.
        const unsigned lo = c[0][fragment] + (c[1][fragment] << 8);
        const unsigned hi = c[2][fragment] + (c[3][fragment] << 8);
        // z < (4*K*255 + K)*q < 2^32*q, so a single REDC suffices.
        dst[d * n + coeff] = ctx.redc(lo + ((unsigned long long)hi << 16));
      }
    }
  }
}
