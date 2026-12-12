#include "common.cuh"

/**
 * @brief Materialize signed two's-complement coefficient limbs into canonical
 *        RNS Montgomery storage.
 *
 * The source uses u32 limb-major layout [limb][coeff], little-endian by limb.
 * The destination uses Ren's standard RNS layout [prime][coeff], with each
 * limb stored as (coeff mod p_i) * R mod p_i.
 */
template <typename T, unsigned int LimbCount>
__global__ void
ren_to_rns_limbs(const unsigned int *__restrict__ src, T *__restrict__ dst,
                 unsigned long long n, unsigned long long num_primes,
                 const T *__restrict__ primes, const T *__restrict__ p_inv,
                 const T *__restrict__ r2, const T *__restrict__ radix32) {
  static_assert(LimbCount > 0, "LimbCount must be positive");

  unsigned long long gid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long total = n * num_primes;
  if (gid >= total)
    return;

  unsigned long long p_idx = gid / n;
  unsigned long long coeff_idx = gid - p_idx * n;
  const T q = __ldg(&primes[p_idx]);
  const RenMontCtx<T> mont(q, __ldg(&p_inv[p_idx]));
  const T r2_p = __ldg(&r2[p_idx]);
  const T radix = __ldg(&radix32[p_idx]);
  // Sign-extend the coefficient before folding its two's-complement limbs.
  const bool is_negative =
      (src[(unsigned long long)(LimbCount - 1) * n + coeff_idx] &
       0x80000000U) != 0;
  const T sign = is_negative ? mont.neg(mont.mul((T)1, r2_p)) : (T)0;
  T acc = sign;
  for (int w = (int)LimbCount - 1; w >= 0; --w)
    acc =
        mont.add(mont.mul(acc, radix),
                 mont.mul((T)src[(unsigned long long)w * n + coeff_idx], r2_p));
  dst[gid] = acc;
}

/**
 * @brief Extends a coefficient-domain polynomial by adding new primes.
 *
 * Existing limbs are copied through unchanged because storage is already
 * canonical Montgomery under the old basis. Newly added limbs are computed
 * with the same residue-aware lift as the general base-change kernel,
 * specialized to the prefix case where the old primes are the prefix of the
 * new basis.
 *
 * Let m be the product of the old primes and m_i = m / primes_all[i] for
 * i < NumOld. NumOld and NumNew are compile-time basis sizes, and Mode selects
 * the residue convention at compile time.
 *
 * @param src input polynomial. src[i * n + j] is coefficient j modulo
 *            primes_all[i] for i < NumOld, stored in Montgomery form.
 * @param dst output polynomial. dst[i * n + j] is coefficient j modulo
 *            primes_all[i], also stored in Montgomery form.
 * @param n number of coefficients in the polynomial.
 * @param primes_all all output primes, with the old basis as a prefix.
 * @param p_inv_all Montgomery reduction constants for primes_all.
 * @param inv_src m_i^{-1} mod p_i in normal form for the old basis.
 * @param mi_r2_scaled (m_i mod q_j) * R^2 mod q_j, laid out as [new_prime][old_idx].
 * @param prod_r2_scaled (m mod q_j) * R^2 mod q_j for the residue correction term.
 */
template <typename T, unsigned long long NumOld, unsigned long long NumNew,
          RenResidueMode Mode>
__global__ void ren_rns_prefix_extend(const T *__restrict__ src,
                                      T *__restrict__ dst, unsigned long long n,
                                      const T *__restrict__ primes_all,
                                      const T *__restrict__ p_inv_all,
                                      const T *__restrict__ inv_src,
                                      const T *__restrict__ mi_r2_scaled,
                                      const T *__restrict__ prod_r2_scaled) {
  static_assert(NumOld > 0, "NumOld must be positive");
  static_assert(NumNew > NumOld,
                "NumNew must exceed NumOld for prefix extension");

  unsigned long long gid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long total = n * NumNew;
  if (gid >= total)
    return;

  unsigned long long p_idx = gid / n;
  unsigned long long coeff_idx = gid - p_idx * n;
  const T q = __ldg(&primes_all[p_idx]);

  if (p_idx < NumOld) {
    const T value = __ldg(&src[p_idx * n + coeff_idx]);
#if DEBUG >= 1
    assert((unsigned long long)value < (unsigned long long)q);
#endif
    dst[gid] = value;
    return;
  }

  const T pinv_q = __ldg(&p_inv_all[p_idx]);

  T acc = 0;
  double acc_float = 0.0;
  for (unsigned long long old_idx = 0; old_idx < NumOld; ++old_idx) {
    const T p_old = __ldg(&primes_all[old_idx]);
    const T pinv_old = __ldg(&p_inv_all[old_idx]);
    const T a_i = __ldg(&src[old_idx * n + coeff_idx]);

#if DEBUG >= 1
    assert((unsigned long long)a_i < (unsigned long long)p_old);
#endif

    const T t_i = ren_mont_mul(a_i, __ldg(&inv_src[old_idx]), p_old, pinv_old);
    const T term = ren_mont_mul(
        t_i, __ldg(&mi_r2_scaled[p_idx * NumOld + old_idx]), q, pinv_q);
    acc = ren_mod_add(acc, term, q);
    acc_float += (double)t_i / (double)p_old;
  }

  // When this kernel is used to perform the mod-raise part of a bootstrap, errors introduced by floating point are insignificant.
  // If mod-eval is designed to be accurate on [-K, K], then it will be accurate on a very slightly larger interval.
  const long long correction = ren_residue_correction<Mode>(acc_float);
  const T correction_mod =
      ren_mont_mul(__ldg(&prod_r2_scaled[p_idx]),
                   (T)((unsigned long long)correction), q, pinv_q);
  dst[gid] = ren_mod_sub(acc, correction_mod, q);
}
