"""Build scalar kernels for signed coefficient words and Montgomery RNS residues."""

from collections.abc import Iterable, Sequence
from dataclasses import replace

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.engine.rules.modular import limb_constant, mod_add, mod_sub, mont_mul
from ren.ir import Node, Op
from ren.ir.node import from_rns_limb_count
from ren.montgomery import context
from ren.ring import Domain, Residue
from ren.tables import base_change_host_tables, crt_precompute


def _horner(words: Sequence[Node], acc: Node, prime: Node, pinv: Node, r2: Node, radix: Node) -> Node:
    """Append little-endian u32 words to a Montgomery-encoded accumulator."""
    for word in reversed(words):
        shifted = mont_mul(acc, radix, prime, pinv)
        encoded_word = mont_mul(word.cast(prime.dtype), r2, prime, pinv)
        acc = mod_add(shifted, encoded_word, prime)
    return acc


def _to_rns(kernel: Node, src: Node, dst: Node, value: Node) -> Node:
    """Encode signed word planes, with one work item per output residue."""
    ring, words = value.arg.ring, value.arg.limb_count
    idx = Node(Op.GIDX, dtypes.index)
    limb = idx >> (ring.n.bit_length() - 1)
    coeff = idx & (ring.n - 1)

    def table(values: Iterable[int]) -> Node:
        return limb_constant(values, ring.dtype, limb)

    contexts = [context(ring.dtype, prime) for prime in ring.moduli]
    prime = table(ring.moduli)
    pinv = table(ctx.p_inv for ctx in contexts)
    r2 = table(ctx.r2 for ctx in contexts)
    radix = table((ctx.radix << 32) % ctx.modulus for ctx in contexts)
    negative_one = table(-ctx.radix % ctx.modulus for ctx in contexts)

    packed = [src.index(coeff + h * ring.n).load() for h in range(words)]
    # Starting at -1 subtracts 2**(32 * words) after all the Horner steps.
    initial = (packed[-1] >= (1 << 31)).where(negative_one, 0)
    encoded = _horner(packed, initial, prime, pinv, r2, radix)
    return kernel.replace(src=(dst.index(idx).store(encoded),), arg=replace(kernel.arg, ring=ring, domain=Domain.COEFF))


def _word(value: int, h: int) -> int:
    return (value >> (32 * h)) & 0xFFFFFFFF


def _from_rns(kernel: Node, src: Node, dst: Node) -> Node:
    """Reconstruct one coefficient per work item using fixed-width Garner CRT."""
    ring = kernel.arg.ring
    coeff = Node(Op.GIDX, dtypes.index)
    dtype = ring.dtype
    wide = dtypes.uint64 if dtype is dtypes.uint32 else dtypes.uint128
    acc = [Node.const(0, dtypes.uint32)] * from_rns_limb_count(ring)
    prefixes, inverses = crt_precompute(ring.moduli)
    for i, (p, prefix, inverse) in enumerate(zip(ring.moduli, prefixes, inverses, strict=True)):
        ctx = context(dtype, p)
        prime, pinv = Node.const(p, dtype), Node.const(ctx.p_inv, dtype)
        r2, radix = Node.const(ctx.r2, dtype), Node.const((ctx.radix << 32) % p, dtype)

        # The accumulated integer is smaller than the prefix product.
        used = ((prefix - 1).bit_length() + 31) // 32
        residue = _horner(acc[:used], Node.const(0, dtype), prime, pinv, r2, radix)
        row = src.index(coeff + i * ring.n).load() % prime
        delta = mod_sub(row, residue, prime)
        # Multiplying the encoded delta by the ordinary inverse yields an ordinary digit.
        digit = mont_mul(delta, Node.const(inverse, dtype), prime, pinv).cast(wide)

        carry = Node.const(0, wide)
        updated = ((prefix * p - 1).bit_length() + 31) // 32
        for h in range(updated):
            total = Node.const(_word(prefix, h), wide) * digit + acc[h].cast(wide) + carry
            acc[h] = total.cast(dtypes.uint32)
            carry = total >> 32

    # A more significant unequal word supersedes the comparison of lower words.
    above_half = Node.const(False, dtypes.bool)
    for h, word in enumerate(acc):
        half_word = Node.const(_word(ring.q // 2, h), dtypes.uint32)
        above_half = word.eq(half_word).where(above_half, word > half_word)

    stores = []
    borrow = Node.const(0, dtypes.uint32)
    for h, word in enumerate(acc):
        q_word = Node.const(_word(ring.q, h), dtypes.uint32)
        centered = above_half.where(word - q_word - borrow, word)
        stores.append(dst.index(coeff + h * ring.n).store(centered))
        borrow = word.eq(q_word).where(borrow, (word < q_word).cast(dtypes.uint32))
    # A single-limb iteration space gives GIDX one work item per coefficient.
    return kernel.replace(src=tuple(stores), arg=replace(kernel.arg, ring=ring[:1], domain=Domain.COEFF))


def _base_change(kernel: Node, src: Node, dst: Node, value: Node) -> Node | None:
    """Lift each coefficient using the CUDA kernels' weighted CRT and binary64 correction."""
    src_ring, dst_ring = kernel.arg.ring, value.arg.ring
    if src_ring.n != dst_ring.n or src_ring.dtype is not dst_ring.dtype or dst_ring.is_quotient_of(src_ring):
        return None
    dtype = src_ring.dtype
    tables = base_change_host_tables(src_ring.moduli, dst_ring.moduli, dtype)
    weights = tables.mi_r2_scaled.reshape(len(dst_ring.moduli), len(src_ring.moduli))
    idx = Node(Op.GIDX, dtypes.index)
    rows = {p: src.index(idx + i * src_ring.n).load() for i, p in enumerate(src_ring.moduli)}

    # For Q = prod(p_i), the ordinary partial is t_i = a_i * (Q/p_i)^-1 mod p_i.
    partials = []
    ratio = Node.const(0, dtypes.float64)
    for (p, row), inverse in zip(rows.items(), tables.inv_src, strict=True):
        prime = Node.const(p, dtype)
        pinv = Node.const(context(dtype, p).p_inv, dtype)
        partial = mont_mul(row, Node.const(int(inverse), dtype), prime, pinv)
        partials.append(partial)
        ratio = ratio + partial.cast(dtypes.float64) / prime.cast(dtypes.float64)

    # CUDA truncates a nonnegative ratio or applies llround, which rounds ties up.
    correction = ratio.cast(dtype)
    if value.arg.residue == Residue.BALANCED:
        fraction = ratio - correction.cast(dtypes.float64)
        correction = (fraction < Node.const(0.5, dtypes.float64)).where(correction, correction + 1)

    stores = []
    for d, q in enumerate(dst_ring.moduli):
        if q in rows:
            encoded = rows[q]
        else:
            prime = Node.const(q, dtype)
            pinv = Node.const(context(dtype, q).p_inv, dtype)
            # The R^2-scaled weights put each ordinary product into Montgomery form.
            encoded = Node.const(0, dtype)
            for partial, weight in zip(partials, weights[d], strict=True):
                encoded = mod_add(encoded, mont_mul(partial, Node.const(int(weight), dtype), prime, pinv), prime)
            adjustment = mont_mul(correction, Node.const(int(tables.prod_r2_scaled[d]), dtype), prime, pinv)
            encoded = mod_sub(encoded, adjustment, prime)
        stores.append(dst.index(idx + d * src_ring.n).store(encoded))
    return kernel.replace(src=tuple(stores), arg=replace(kernel.arg, ring=src_ring[:1], domain=Domain.COEFF))


def _single_prime_rescale(kernel: Node, src: Node, dst: Node, value: Node) -> Node | None:
    """Round each coefficient divided by one removed endpoint prime, one work item per output residue."""
    src_ring, dst_ring = kernel.arg.ring, value.arg
    if src_ring.n != dst_ring.n or src_ring.dtype is not dst_ring.dtype:
        return None
    n, dtype = src_ring.n, src_ring.dtype
    if dst_ring.moduli == src_ring.moduli[:-1]:
        dropped_index, kept_offset = len(dst_ring.moduli), 0
    elif dst_ring.moduli == src_ring.moduli[1:]:
        dropped_index, kept_offset = 0, n
    else:
        return None

    g = Node(Op.GIDX, dtypes.index)
    limb, coeff = g >> (n.bit_length() - 1), g & (n - 1)
    b = src_ring.moduli[dropped_index]
    dropped = context(dtype, b)
    raw = src.index(coeff + dropped_index * n).load()
    remainder = mont_mul(raw, Node.const(1, dtype), Node.const(b, dtype), Node.const(dropped.p_inv, dtype))

    primes = dst_ring.moduli
    contexts = tuple(context(dtype, p) for p in primes)
    inverses = tuple(pow(b, -1, p) for p in primes)
    q = limb_constant(primes, dtype, limb)
    pinv = limb_constant((c.p_inv for c in contexts), dtype, limb)
    inv_mont = limb_constant((inv * c.radix % c.modulus for inv, c in zip(inverses, contexts, strict=True)), dtype, limb)
    inv_r2 = limb_constant((inv * c.r2 % c.modulus for inv, c in zip(inverses, contexts, strict=True)), dtype, limb)
    one_mont = limb_constant((c.radix % c.modulus for c in contexts), dtype, limb)

    # Round(x/b) = (x - r)/b + [r > b//2]. Scale the encoded x and ordinary r
    # separately so Montgomery multiplication also reduces noncanonical input words.
    kept = src.index(g + kept_offset).load()
    scaled_x = mont_mul(kept, inv_mont, q, pinv)
    scaled_r = mont_mul(remainder, inv_r2, q, pinv)
    rounded = mod_add(mod_sub(scaled_x, scaled_r, q), (remainder > b // 2).where(one_mont, 0), q)
    return kernel.replace(src=(dst.index(g).store(rounded),), arg=replace(kernel.arg, ring=dst_ring, domain=Domain.COEFF))


_src, _dst = pat.src(Op.PARAM), pat.dst(Op.PARAM)
rns_lowerings = rules([
    (pat.kernel.sink(_dst.store(pat.value(Op.TO_RNS, (_src,)))), _to_rns),
    (pat.kernel.sink(_dst.store(pat(Op.FROM_RNS, (_src,)))), _from_rns),
    (pat.kernel.sink(_dst.store(pat.value(Op.TO_RING, (_src,)))), _base_change),
    (pat.kernel.sink(_dst.store(pat.value(Op.RESCALE, (_src,)))), _single_prime_rescale),
])
