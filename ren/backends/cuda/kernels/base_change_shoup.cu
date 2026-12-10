#include "common.cuh"

using RenShoupWord = unsigned long long;

template <int K, int D> struct RenShoupBasis {
  RenShoupWord src_primes[K], src_weights[K], src_quotients[K];
  RenShoupWord dst_primes[D], dst_weights[D][K], dst_quotients[D][K];
  RenShoupWord negative_products[D];
  unsigned dst_src[D];
};

// For R = 2^64 and w' = floor(R*w/q), a*w - high(a*w')*q is
// nonnegative and less than (1+a/R)*q. Both products can wrap in the low word.
template <int K, int D, RenResidueMode Mode, const RenShoupBasis<K, D> &basis>
__global__ void ren_base_change_shoup(const RenShoupWord *__restrict__ src,
                                      RenShoupWord *__restrict__ dst,
                                      unsigned long long n) {
  static_assert(K >= 1 && K <= 3);
  using T = RenShoupWord;
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= n)
    return;

  T inputs[K], partials[K];
  float estimate = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) {
    const T a = inputs[i] = src[i * n + x];
    const T p = basis.src_primes[i];
    const T v =
        a * basis.src_weights[i] - __umul64hi(a, basis.src_quotients[i]) * p;
    partials[i] = v >= p ? v - p : v;
    estimate += (float)partials[i] * (float)(1.0 / (double)p);
  }
  estimate += Mode == RenResidueMode::Balanced ? 0.5f : 0.0f;
  unsigned correction = __float2uint_rd(estimate);
  // With at most three ratios in [0,1], FP32 conversion, reciprocal and
  // accumulation error is below 2^-18. Match the scalar FP64 calculation
  // on either side of an integer boundary (after the balanced-mode bias).
  if (fabsf(estimate - rintf(estimate)) <= 0x1p-16f) {
    double accurate = 0;
#pragma unroll
    for (int i = 0; i < K; ++i)
      accurate += __ddiv_rn((double)partials[i], (double)basis.src_primes[i]);
    correction = (unsigned)ren_residue_correction<Mode>(accurate);
  }
#pragma unroll
  for (int d = 0; d < D; ++d) {
    if (basis.dst_src[d] < K) {
      dst[d * n + x] = inputs[basis.dst_src[d]];
      continue;
    }
    T low = 0, quotients = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) {
      low += partials[i] * basis.dst_weights[d][i];
      quotients += __umul64hi(partials[i], basis.dst_quotients[d][i]);
    }
    const T q = basis.dst_primes[d];
    // All partials are below R/2 and correction <= K, so z < 2.5*K*q.
    // Dispatch ensures this sum fits in one word even if intermediates wrap.
    T z = low - quotients * q + correction * basis.negative_products[d];
    // The bootstrap primes lie close to powers of two. Here z / radix < 8,
    // so folding the high bits leaves a value in (-q, 2q). If q > radix,
    // only a negative folded value needs correction; it wraps above q.
    const int shift = 63 - __clzll(q + q / 2);
    const T radix = 1ULL << shift;
    const T delta = q < radix ? radix - q : q - radix;
    if (delta < radix / 16) {
      const T folded = (z & (radix - 1)) + (z >> shift) * (radix - q);
      dst[d * n + x] = folded >= q ? folded + (q > radix ? q : -q) : folded;
      continue;
    }
    if constexpr (K >= 2)
      if (z >= 4 * q)
        z -= 4 * q;
    if (z >= 2 * q)
      z -= 2 * q;
    dst[d * n + x] = z >= q ? z - q : z;
  }
}
