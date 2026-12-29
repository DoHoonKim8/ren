"""Build scalar kernels for RNS basis changes and conversions to and from signed coefficient words."""

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.engine.rules.modular import mod_add, mod_sub, mont_mul, mont_reduce
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ToRingArg, from_rns_limb_count
from ren.montgomery import context
from ren.ring import Residue, RingSpec
from ren import tables


def _rns_call(kernel: Node, inputs: tuple[Node, ...], *effects: Node) -> Node:
    info = KernelInfo(kernel.arg.device, name=kernel.arg.name)
    return Node.linear(kernel.replace(src=effects, arg=info).call(*inputs))


def _horner_step(acc: Node, word: Node, prime: Node, pinv: Node, r2: Node, radix: Node) -> Node:
    """Append one u32 word to a Montgomery-encoded residue."""
    shifted = mont_mul(acc, radix, prime, pinv)
    encoded = mont_mul(word.cast(prime.dtype), r2, prime, pinv)
    return mod_add(shifted, encoded, prime)


def _to_rns(kernel: Node, out: Node, conversion: Node) -> Node:
    """Encode a signed coefficient modulo one prime per work item."""
    ring, device, words = conversion.arg.ring, kernel.arg.device, conversion.arg.limb_count
    n, dtype = ring.n, ring.dtype
    rt = tables.ring(ring)
    constants = (rt.primes, rt.mont_p_inv, rt.mont_r2, rt.mont_radix32)
    inputs = (out, conversion.src[0], *constants)
    dst, src, primes, pinvs, r2s, radixes = (Node.param(slot, arg) for slot, arg in enumerate(inputs))

    idx = Node.gidx(ring.storage_size)
    i, coeff = idx >> (n.bit_length() - 1), idx & (n - 1)
    prime, pinv = primes.index(i).load(), pinvs.index(i).load()
    r2, radix = r2s.index(i).load(), radixes.index(i).load()

    # Only the most significant word is signed. Subtract 2^32 in Montgomery form when its sign bit is set.
    top = src.index(coeff + (words - 1) * n).load()
    encoded = mont_mul(top.cast(dtype), r2, prime, pinv)
    result = mod_sub(encoded, (top < 1 << 31).where(0, radix), prime)
    if words > 1:
        acc, first = Node.register(0, 1, dtype, device), Node.const(0, dtypes.index)
        start = acc.index(first).store(result)
        k = Node.range(words - 1, 0)
        partial = acc.after(start, k).index(first)
        word = src.index(coeff + (words - 2 - k) * n).load()
        reduced = partial.store(_horner_step(partial.load(), word, prime, pinv, r2, radix)).end(k)
        result = acc.after(reduced).index(first).load()

    return _rns_call(kernel, inputs, dst.index(idx).store(result))


def _from_rns(kernel: Node, out: Node, conversion: Node) -> Node:
    """Replace a FROM_RNS kernel by a call of the scalar kernel that reconstructs one coefficient per work item.

    Garner CRT runs on a register of u32 words. The tables are arguments of the call, so rings of the same shape share the generated source.
    """
    ring, device = kernel.arg.ring, kernel.arg.device
    n, dtype, words = ring.n, ring.dtype, from_rns_limb_count(ring)
    u32, wide = dtypes.uint32, dtypes.uint64 if ring.dtype is dtypes.uint32 else dtypes.uint128
    coeff, first = Node.gidx(n), Node.const(0, dtypes.index)
    rt = tables.ring(ring)
    constants = (rt.primes, rt.mont_p_inv, rt.mont_r2, rt.mont_radix32, rt.crt_inverses, rt.crt_partial_prods, rt.crt_q_half, rt.crt_q)
    inputs = (out, conversion.src[0], *constants)
    dst, src, primes, pinvs, r2s, radixes, inverses, prefixes, half, q = (Node.param(slot, arg) for slot, arg in enumerate(inputs))

    # Registers keep one word type, so the uint128 products stay inside an iteration.
    acc = Node.register(0, words, u32, device)
    residue, carry = Node.register(1, 1, dtype, device), Node.register(2, 1, dtype, device)
    above, borrow = Node.register(3, 1, u32, device), Node.register(4, 1, u32, device)

    w = Node.range(words, 0)
    cleared = acc.index(w).store(Node.const(0, u32)).end(w)

    i = Node.range(len(ring.moduli), 1)
    prime, pinv = primes.index(i).load(), pinvs.index(i).load()
    r2, radix = r2s.index(i).load(), radixes.index(i).load()
    # Loop bounds cannot come from a table. A prime fits in per_prime words, so the product of i primes fits in i * per_prime.
    per_prime, limit = dtype.itemsize // 4, Node.const(words, dtypes.index)
    used = (i * per_prime < limit).where(i * per_prime, limit)
    updated = ((i + 1) * per_prime < limit).where((i + 1) * per_prime, limit)
    acc_i = acc.after(cleared, i)

    # Reduce the accumulated words modulo this prime, most significant word first.
    reset = residue.after(i).index(first).store(Node.const(0, dtype))
    k = Node.range(used, 2)
    partial = residue.after(reset, k).index(first)
    word = acc_i.index(used - 1 - k).load()
    reduced = partial.store(_horner_step(partial.load(), word, prime, pinv, r2, radix)).end(k)
    # A stored word may exceed the prime. The difference then stays congruent and below the word
    # radix, which the Montgomery product with a reduced inverse accepts.
    delta = mod_sub(src.index(coeff + i * n).load(), residue.after(reduced).index(first).load(), prime)
    # Multiplying the encoded delta by the ordinary inverse yields an ordinary digit.
    digit = mont_mul(delta, inverses.index(i).load(), prime, pinv).cast(wide)

    # Add digit * prefix. The carry out of a word fits the word type of the ring.
    no_carry = carry.after(i).index(first).store(Node.const(0, dtype))
    h = Node.range(updated, 3)
    carried = carry.after(no_carry, h).index(first)
    prefix_word = prefixes.index(i * words + h).load()
    total = prefix_word.cast(wide) * digit + acc_i.index(h).load().cast(wide) + carried.load().cast(wide)
    added = acc_i.index(h).store(total.cast(u32))
    combined = carry.after(added).index(first).store((total >> 32).cast(dtype)).end(h).end(i)
    result = acc.after(combined)

    # A more significant unequal word supersedes the comparison of lower words.
    equal = above.index(first).store(Node.const(0, u32))
    c = Node.range(words, 4)
    exceeds = above.after(equal, c).index(first)
    word, half_word = result.index(c).load(), half.index(c).load()
    compared = exceeds.store(word.eq(half_word).where(exceeds.load(), (word > half_word).cast(u32))).end(c)
    above_half = above.after(compared).index(first).load().ne(0)

    # Subtract q from values above half, carrying the borrow into the next word.
    no_borrow = borrow.index(first).store(Node.const(0, u32))
    s = Node.range(words, 5)
    borrowed = borrow.after(no_borrow, s).index(first)
    word, q_word = result.index(s).load(), q.index(s).load()
    written = dst.index(coeff + s * n).store(above_half.where(word - q_word - borrowed.load(), word))
    next_borrow = word.eq(q_word).where(borrowed.load(), (word < q_word).cast(u32))
    centered = borrow.after(written).index(first).store(next_borrow).end(s)
    return _rns_call(kernel, inputs, centered)


def _weighted_sum(digits: list[Node], ring: RingSpec, q: int) -> Node:
    """Evaluate a nonempty prefix of ordinary mixed-radix digits in Montgomery form modulo q."""
    dtype = ring.dtype
    ctx = context(dtype, q)
    prime, pinv = Node.const(q, dtype), Node.const(ctx.p_inv, dtype)
    wide = dtypes.uint64 if dtype is dtypes.uint32 else dtypes.uint128
    # Factor i is (p0 ... p[i-1]) * R² mod q. One REDC per group leaves one factor R.
    factor, bound = ctx.r2, 0
    acc = None
    groups = []
    for digit, p in zip(digits, ring.moduli):
        # Split before adding a term that could violate the REDC input bound.
        maximum = (p - 1) * factor
        if acc is not None and bound + maximum >= q * ctx.radix:
            groups.append(mont_reduce(acc, prime, pinv))
            acc, bound = None, 0
        term = digit.cast(wide) * factor
        acc = term if acc is None else acc + term
        bound += maximum
        factor = factor * p % q
    assert acc is not None
    result = mont_reduce(acc, prime, pinv)
    for group in groups:
        result = mod_add(result, group, prime)
    return result


def _to_ring(kernel: Node, out: Node, conversion: Node) -> Node | None:
    """Recover Garner digits once per coefficient, then evaluate them in every new modulus."""
    ring, target = kernel.arg.ring, conversion.arg.ring
    if target.is_quotient_of(ring):
        return None

    inputs = (out, conversion.src[0])
    dst, src = (Node.param(slot, arg) for slot, arg in enumerate(inputs))
    stores, _ = bconv_stores(ring, conversion.arg, dst, src)
    return _rns_call(kernel, inputs, *stores)


def bconv_stores(ring: RingSpec, conversion: ToRingArg, dst: Node, src: Node, *, local: bool = False) -> tuple[list[Node], list[Node]]:
    """Share the exact Garner digits and stores across standalone and fused lowerings."""
    target = conversion.ring
    idx = Node.gidx(ring.n)
    rows = {p: src.index(Node.const(i, dtypes.index) if local else idx + i * ring.n).load() for i, p in enumerate(ring.moduli)}
    radix = 1 << (ring.dtype.itemsize * 8)
    negative = Node.const(0, dtypes.bool) if conversion.residue is Residue.BALANCED else None
    digits: list[Node] = []
    _, inverses = tables.crt_precompute(ring.moduli)
    for p, inverse in zip(ring.moduli, inverses):
        prime, pinv = Node.const(p, ring.dtype), Node.const(context(ring.dtype, p).p_inv, ring.dtype)
        delta = mod_sub(rows[p], _weighted_sum(digits, ring, p), prime) if digits else rows[p]
        # As in FROM_RNS, the ordinary inverse removes the prefix and REDC removes the Montgomery factor.
        digit = mont_mul(delta, Node.const(inverse, ring.dtype), prime, pinv)
        digits.append(digit)
        if negative is not None:
            # The digits of Q // 2 are p_i // 2. The highest differing digit decides the sign.
            negative = digit.eq(p // 2).where(negative, digit > p // 2)

    stores = []
    for j, q in enumerate(target.moduli):
        if q in rows:
            value = rows[q]
        else:
            value = _weighted_sum(digits, ring, q)
            if negative is not None:
                correction = Node.const(ring.q * radix % q, ring.dtype)
                value = negative.where(mod_sub(value, correction, Node.const(q, ring.dtype)), value)
        stores.append(dst.index(idx + j * ring.n).store(value))
    return stores, digits


rns_lowerings = rules([
    (pat.kernel.sink(pat.out(Op.PARAM).store(pat.conversion(Op.TO_RING))), _to_ring),
    (pat.kernel.sink(pat.out(Op.PARAM).store(pat.conversion(Op.TO_RNS))), _to_rns),
    (pat.kernel.sink(pat.out(Op.PARAM).store(pat.conversion(Op.FROM_RNS))), _from_rns),
])
