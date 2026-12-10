#include "common.cuh"

// Quotient rescale by P = product(p_i), with three removed primes.
// In normal form y_q = x_q/P - sum_i(t_i/p_i) + correction (mod q).
// A warp converts 16 coefficients across eight retained primes at a time.
template <typename T, unsigned long long NumRemoved, unsigned long long NumDst>
__global__ void ren_rescale_mma(
    const T *__restrict__ src, T *__restrict__ dst, unsigned long long n,
    const T *__restrict__ src_primes, const T *__restrict__ dst_primes,
    const T *__restrict__ src_p_inv, const T *__restrict__ dst_p_inv,
    const unsigned *__restrict__ removed_src_indices,
    const unsigned *__restrict__ dst_src_indices, const T *__restrict__ inv_src,
    const unsigned *__restrict__ weights, const T *__restrict__ inv_prod_mont) {
  static_assert(sizeof(T) == 8 && NumRemoved == 3);
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const unsigned group = lane / 4, part = lane % 4;
  const auto first =
      ((unsigned long long)blockIdx.x * (blockDim.x / 32) + warp) * 16;
  if (first >= n)
    return;

  // Each of the first 16 lanes normalizes one coefficient. Match the scalar
  // FP64 rounding near a discontinuity. Summing three FP32 ratios (each
  // <= 1) with the half-unit bias incurs absolute error below 2^-18.
  T partials[NumRemoved + 1] = {};
  if (lane < 16 && first + lane < n) {
    float estimate = 0;
#pragma unroll
    for (int i = 0; i < NumRemoved; ++i) {
      const unsigned idx = removed_src_indices[i];
      const T p = src_primes[idx];
      partials[i] = ren_mont_mul(src[idx * n + first + lane], inv_src[i], p,
                                 src_p_inv[idx]);
      estimate += __fdiv_rn((float)partials[i], (float)p);
    }
    const float shifted = estimate + 0.5f;
    if (fabsf(shifted - rintf(shifted)) > 0x1p-16f) {
      partials[NumRemoved] = __float2uint_rd(shifted);
    } else {
      double quotient = 0;
#pragma unroll
      for (int i = 0; i < NumRemoved; ++i)
        quotient +=
            (double)partials[i] / (double)src_primes[removed_src_indices[i]];
      partials[NumRemoved] = (T)llround(quotient);
    }
  }

  // The A fragment holds two groups of 16 K bytes, each with rows 0:8
  // and 8:16. Its last eight bytes hold the correction and seven zeros.
  unsigned a[2][2];
#pragma unroll
  for (int i = 0; i < NumRemoved + 1; ++i) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const unsigned owner = group + 8 * half;
      const unsigned lo =
          __shfl_sync(0xffffffffU, (unsigned)partials[i], owner);
      const unsigned hi =
          __shfl_sync(0xffffffffU, (unsigned)(partials[i] >> 32), owner);
      if (part / 2 == i % 2)
        a[i / 2][half] = part % 2 ? hi : lo;
    }
  }

  for (unsigned base = 0; base < NumDst; base += 8) {
    unsigned c[8][4];
#pragma unroll
    for (int digit = 0; digit < 8; ++digit) {
      const auto *b = weights + ((base / 8 * 16 + digit) * 32) + lane;
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                   : "=r"(c[digit][0]), "=r"(c[digit][1]), "=r"(c[digit][2]),
                     "=r"(c[digit][3])
                   : "r"(a[0][0]), "r"(a[0][1]), "r"(a[1][0]), "r"(a[1][1]),
                     "r"(b[0]), "r"(b[8 * 32]), "r"(0));
    }
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const unsigned d = base + 2 * part + col;
      if (d >= NumDst)
        continue;
      const RenMontCtx<T> ctx(dst_primes[d], dst_p_inv[d]);
      const unsigned src_idx = dst_src_indices[d];
      const T inv_prod = inv_prod_mont[d];
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const auto coeff = first + group + row * 8;
        if (coeff >= n)
          continue;
        const unsigned fragment = row * 2 + col;
        // Each pair is at most (24*255^2 + 3*255)*257, which fits in u32.
        unsigned pairs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          pairs[j] = c[2 * j][fragment] + (c[2 * j + 1][fragment] << 8);
        const T even = (T)pairs[0] | ((T)pairs[2] << 32);
        const T odd = (T)pairs[1] | ((T)pairs[3] << 32);
        using Wide = unsigned __int128;
        // The CRT contribution is below (24*255+3)*q and the retained
        // product below q^2. q < R/2 keeps their sum inside REDC's q*R bound.
        const Wide crt = (Wide)even + ((Wide)odd << 16);
        dst[d * n + coeff] =
            ctx.redc(crt + (Wide)src[src_idx * n + coeff] * inv_prod);
      }
    }
  }
}
