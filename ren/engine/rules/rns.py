"""Build the scalar kernel that reconstructs signed coefficient words from Montgomery RNS residues."""

from dataclasses import replace

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.engine.rules.modular import mod_add, mod_sub, mont_mul
from ren.ir import Node, Op
from ren.ir.node import from_rns_limb_count
from ren.ring import Domain
from ren.tables import Tables


def bind_from_rns_tables(conversion: Node, x: Node, device: str) -> Node:
    """Give FROM_RNS its table buffers as sources, in the order the lowering reads them.

    Kernelize binds them as arguments of the kernel, as it does for the rotation factors of ROTATE.
    """
    assert x.ring is not None, "FROM_RNS expects ring"
    tables = Tables(device).ring(x.ring)
    buffers = (
        tables.primes,
        tables.mont_p_inv,
        tables.mont_r2,
        tables.mont_radix32,
        tables.crt_inverses,
        tables.crt_partial_prods,
        tables.crt_q_half,
        tables.crt_q,
    )
    return conversion.replace(src=(x, *(Node.from_buffer(buffer) for buffer in buffers)))


def _from_rns(kernel: Node, dst: Node, conversion: Node) -> Node:
    """Reconstruct one coefficient per work item using Garner CRT on a register of u32 words.

    The tables are arguments of the kernel, so rings of one shape share it.
    """
    ring, device = kernel.arg.ring, kernel.arg.device
    n, dtype, words = ring.n, ring.dtype, from_rns_limb_count(ring)
    u32, wide = dtypes.uint32, dtypes.uint64 if ring.dtype is dtypes.uint32 else dtypes.uint128
    coeff, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    src, primes, pinvs, r2s, radixes, inverses, prefixes, half, q = conversion.src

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
    encoded_word = mont_mul(acc_i.index(used - 1 - k).load().cast(dtype), r2, prime, pinv)
    reduced = partial.store(mod_add(mont_mul(partial.load(), radix, prime, pinv), encoded_word, prime)).end(k)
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
    # A single-limb iteration space gives GIDX one work item per coefficient.
    return kernel.replace(src=(centered,), arg=replace(kernel.arg, ring=ring[:1], domain=Domain.COEFF))


rns_lowerings = rules([
    (pat.kernel.sink(pat.dst(Op.PARAM).store(pat.conversion(Op.FROM_RNS))), _from_rns),
])
