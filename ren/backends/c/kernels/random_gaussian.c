// Discrete Gaussian samplers on [prime][coeff] Montgomery storage, see
// DiscreteGaussianTables. primes, p_inv and r2 are the ring's tables.
// The lowering defines coeff_t, REN_N, REN_NUM_PRIMES, REN_SAMPLE_BITS,
// REN_NUM_Z and modular helpers.

#define REN_NUM_LANES (1ULL << (REN_NUM_Z - 1))

typedef struct {
  unsigned int split_point;
#if REN_SAMPLE_BITS == 8
  signed char children[3];
#elif REN_SAMPLE_BITS == 16
  short children[3];
#else
  int children[3];
#endif
} REN_NAME(tree_node);

static inline unsigned long long REN_NAME(combine)(unsigned long long a,
                                                   unsigned long long b,
                                                   unsigned long long z,
                                                   unsigned long long p) {
  const unsigned __int128 sum = mod_add_u64(a, b, p);
  return mod_sub_u64((unsigned long long)(sum * z % p), b, p);
}

// The sample whose tree walk reads the block words w from w[pos]. A node
// compares its split point with the current word, then moves to a child node,
// consuming the word on equality, or ends at a leaf value, whose sign is the
// low bit of the next word.
static inline long long REN_NAME(sample_tree)(const unsigned int *tree,
                                              const unsigned int w[16],
                                              unsigned int pos) {
  for (;;) {
    if (pos + 1 >= 16)
      __builtin_trap();
    // Copy from the 32-bit table before reading the narrower child fields.
    REN_NAME(tree_node) node;
    __builtin_memcpy(&node, tree, sizeof node);
    const unsigned int split = node.split_point;
    const int branch = (w[pos] > split) + (w[pos] >= split);
    const long long child = node.children[branch];
    if (child >= 0)
      return (w[pos + 1] & 1) ? -child : child;
    tree += ~child * (sizeof node / sizeof *tree);
    pos += branch == 1;
  }
}

// Coefficient idx walks the tree with the words of block idx.
REN_KERNEL void REN_NAME(random_gaussian)(
    coeff_t *restrict dst, const unsigned int *restrict key,
    const coeff_t *primes, const coeff_t *p_inv, const coeff_t *r2,
    unsigned long long stream_id, const unsigned int *tree) {
  for (unsigned long long idx = 0; idx < REN_N; ++idx) {
    unsigned int w[16];
    chacha_block(w, key, stream_id, idx);
    const long long v = REN_NAME(sample_tree)(tree, w, 0);
    for (unsigned long long i = 0; i < REN_NUM_PRIMES; ++i)
      dst[i * REN_N + idx] = mont_mul((coeff_t)signed_mod(v, primes[i]), r2[i],
                                      primes[i], p_inv[i]);
  }
}

// Large standard deviations combine base samples as in section 5.1 of
// https://eprint.iacr.org/2017/259.pdf, with the REN_NUM_Z weights in z.
// Each lane draws two samples from words 0 and 8 of its block. Combine
// pairs as z * (a + b) - b modulo each prime, starting with the last weight.
// Each remaining weight halves the number of lanes until only lane 0 remains.
REN_KERNEL void REN_NAME(random_large_gaussian)(
    coeff_t *restrict dst, const unsigned int *restrict key,
    const coeff_t *primes, const coeff_t *p_inv, const coeff_t *r2,
    unsigned long long stream_id, const unsigned int *tree,
    const unsigned long long *z) {
  for (unsigned long long idx = 0; idx < REN_N; ++idx) {
    long long s[2 * REN_NUM_LANES];
    for (unsigned long long lane = 0; lane < REN_NUM_LANES; ++lane) {
      unsigned int w[16];
      chacha_block(w, key, stream_id, idx * REN_NUM_LANES + lane);
      s[2 * lane] = REN_NAME(sample_tree)(tree, w, 0);
      s[2 * lane + 1] = REN_NAME(sample_tree)(tree, w, 8);
    }
    for (unsigned long long i = 0; i < REN_NUM_PRIMES; ++i) {
      const unsigned long long p = primes[i];
      unsigned long long f[REN_NUM_LANES];
      for (unsigned long long lane = 0; lane < REN_NUM_LANES; ++lane)
        f[lane] = REN_NAME(combine)(signed_mod(s[2 * lane], p),
                                    signed_mod(s[2 * lane + 1], p),
                                    z[REN_NUM_Z - 1], p);
      for (unsigned long long k = REN_NUM_Z - 1; k > 0; --k) {
        const unsigned long long half = 1ULL << (k - 1);
        for (unsigned long long lane = 0; lane < half; ++lane)
          f[lane] = REN_NAME(combine)(f[lane], f[lane + half], z[k - 1], p);
      }
      dst[i * REN_N + idx] =
          mont_mul((coeff_t)f[0], r2[i], (coeff_t)p, p_inv[i]);
    }
  }
}

#undef REN_NUM_LANES
