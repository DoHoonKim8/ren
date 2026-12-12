"""Build the scalar kernel that reconstructs signed coefficient words from Montgomery RNS residues."""

from dataclasses import replace

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.engine.rules.modular import limb_constant, mod_add, mod_sub, mont_mul
from ren.ir import Node, Op
from ren.ir.node import from_rns_limb_count
from ren.montgomery import context
from ren.ring import Domain
from ren.tables import crt_precompute


def _word(value: int, h: int) -> int:
    return (value >> (32 * h)) & 0xFFFFFFFF


def _from_rns(kernel: Node, src: Node, dst: Node) -> Node:
    """Reconstruct one coefficient per work item using Garner CRT on a register of u32 words."""
    ring, device = kernel.arg.ring, kernel.arg.device
    n, dtype, words = ring.n, ring.dtype, from_rns_limb_count(ring)
    u32, wide = dtypes.uint32, dtypes.uint64 if ring.dtype is dtypes.uint32 else dtypes.uint128
    coeff, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    prefixes, inverses = crt_precompute(ring.moduli)
    contexts = [context(dtype, p) for p in ring.moduli]

    # Registers keep one word type, so the uint128 products stay inside an iteration.
    acc = Node.register(0, words, u32, device)
    residue, carry = Node.register(1, 1, dtype, device), Node.register(2, 1, dtype, device)
    above, borrow = Node.register(3, 1, u32, device), Node.register(4, 1, u32, device)

    w = Node.range(words, 0)
    cleared = acc.index(w).store(Node.const(0, u32)).end(w)

    i = Node.range(len(ring.moduli), 1)
    prime, pinv = limb_constant(ring.moduli, dtype, i), limb_constant((c.p_inv for c in contexts), dtype, i)
    r2, radix = limb_constant((c.r2 for c in contexts), dtype, i), limb_constant(((c.radix << 32) % c.modulus for c in contexts), dtype, i)
    # The accumulated integer is smaller than the prefix product.
    used = limb_constant((((prefix - 1).bit_length() + 31) // 32 for prefix in prefixes), u32, i).cast(dtypes.index)
    updated = limb_constant((((prefix * p - 1).bit_length() + 31) // 32 for prefix, p in zip(prefixes, ring.moduli, strict=True)), u32, i)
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
    digit = mont_mul(delta, limb_constant(inverses, dtype, i), prime, pinv).cast(wide)

    # Add digit * prefix. The carry out of a word fits the word type of the ring.
    no_carry = carry.after(i).index(first).store(Node.const(0, dtype))
    h = Node.range(updated.cast(dtypes.index), 3)
    carried = carry.after(no_carry, h).index(first)
    prefix_word = limb_constant((_word(prefix, x) for prefix in prefixes for x in range(words)), u32, i * words + h)
    total = prefix_word.cast(wide) * digit + acc_i.index(h).load().cast(wide) + carried.load().cast(wide)
    added = acc_i.index(h).store(total.cast(u32))
    combined = carry.after(added).index(first).store((total >> 32).cast(dtype)).end(h).end(i)
    result = acc.after(combined)

    # A more significant unequal word supersedes the comparison of lower words.
    equal = above.index(first).store(Node.const(0, u32))
    c = Node.range(words, 4)
    exceeds = above.after(equal, c).index(first)
    word, half_word = result.index(c).load(), limb_constant((_word(ring.q // 2, x) for x in range(words)), u32, c)
    compared = exceeds.store(word.eq(half_word).where(exceeds.load(), (word > half_word).cast(u32))).end(c)
    above_half = above.after(compared).index(first).load().ne(0)

    # Subtract q from values above half, carrying the borrow into the next word.
    no_borrow = borrow.index(first).store(Node.const(0, u32))
    s = Node.range(words, 5)
    borrowed = borrow.after(no_borrow, s).index(first)
    word, q_word = result.index(s).load(), limb_constant((_word(ring.q, x) for x in range(words)), u32, s)
    written = dst.index(coeff + s * n).store(above_half.where(word - q_word - borrowed.load(), word))
    next_borrow = word.eq(q_word).where(borrowed.load(), (word < q_word).cast(u32))
    centered = borrow.after(written).index(first).store(next_borrow).end(s)
    # A single-limb iteration space gives GIDX one work item per coefficient.
    return kernel.replace(src=(centered,), arg=replace(kernel.arg, ring=ring[:1], domain=Domain.COEFF))


_src, _dst = pat.src(Op.PARAM), pat.dst(Op.PARAM)
rns_lowerings = rules([
    (pat.kernel.sink(_dst.store(pat(Op.FROM_RNS, (_src,)))), _from_rns),
])
