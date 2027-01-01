from functools import partial

from ren import tables
from ren.backends.lowering import program, specialized, u64
from ren.context import CUDA_NTT
from ren.dtype import DType, dtypes
from ren.engine.pattern import RuleSet, rules
from ren.ir import Node, Op
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.random import validate_chacha_blocks

from .kernels import load_kernel
from .ntt import _build_merge_ntt_schedule, _build_radix8_ntt_schedule, _radix8_phase


def _tpl(name: str, *args: str) -> str:
    return f"{name}<{', '.join(args)}>"


def _i32(value: int) -> Node:
    return Node.const(value, dtypes.int32)


def _lower_ntt(kernel: Node, out: Node, node: Node, *, arch: str) -> Node:
    """Read the input in the first NTT phase and run later phases in place on the output."""
    ring = kernel.arg.ring
    src = node.src[0]
    rt = tables.ring(ring)
    inverse = node.op is Op.INTT
    ring_tables = (rt.ntt_psis_inv, rt.primes, rt.mont_p_inv, rt.n_inv) if inverse else (rt.ntt_psis, rt.primes, rt.mont_p_inv)
    mode = CUDA_NTT.value
    if mode not in ("default", "handwritten", "generated", "merge"):
        raise ValueError(f"unknown CUDA_NTT mode: {mode}")
    # Only the handwritten kernels have a measured dispatch policy on RTX PRO 6000.
    measured = arch == "sm_120" and (ring.dtype is dtypes.uint32 or len(ring.moduli) >= 5)
    radix8 = ring.n == 65536 and (measured if mode == "default" else mode != "merge")
    suffix = ""
    if radix8:
        phases = _build_radix8_ntt_schedule(ring, inverse=inverse)
        lazy = all(4 * q < 1 << (8 * ring.dtype.itemsize) for q in ring.moduli)
        if mode == "generated":
            return Node.linear(
                *(_radix8_phase(ring, phase, src if i == 0 else out, out, ring_tables, inverse=inverse, lazy=lazy) for i, phase in enumerate(phases))
            )
        suffix = f"<{ring.dtype.name},{str(lazy).lower()}>"
    else:
        phases = _build_merge_ntt_schedule(ring, inverse=inverse)
    n_power = _i32(ring.n.bit_length() - 1)
    source = load_kernel("ntt.cu")
    calls = []
    for phase in phases:
        args = (src, out, *ring_tables, n_power, _i32(phase.logm), _i32(phase.outer_count))
        grid = (*phase.grid_xy, len(ring.moduli))
        name = phase.kernel_name + suffix
        call = program(source, name, args, outs=(1,), global_size=grid, local_size=phase.block, shared_mem=phase.shared_bytes)
        calls.append(call)
        src = out
    return Node.linear(*calls)


def _lower_random(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    key, stream_id = node.src
    rt = tables.ring(ring)
    n, num_primes = ring.n, len(ring.moduli)
    source = load_kernel("rand.cu")

    def sampler_name(name: str, *dtypes_: DType) -> str:
        return _tpl(name, ring.dtype.name, *(dtype.name for dtype in dtypes_))

    if isinstance(node.arg, UniformModQ):
        validate_chacha_blocks(ring.storage_size)
        args = (out, key, rt.primes, stream_id, u64(n), u64(num_primes))
        return Node.linear(program(source, sampler_name("ren_random_uniform_mod_q"), args, outs=(0,), threads=ring.storage_size))

    montgomery = (rt.primes, rt.mont_p_inv, rt.mont_r2)
    match node.arg:
        case DiscreteGaussian(stdev=stdev):
            gaussian = tables.discrete_gaussian(stdev)
            if gaussian.max_coefficient >= 1 << 127:
                raise ValueError("Gaussian coefficient exceeds the signed 128-bit CUDA range")
            sample_dtype = gaussian.base_sample_dtype
            combination = gaussian.sample_combination_table
            if combination is None:
                validate_chacha_blocks(n)
                args = (out, key, *montgomery, stream_id, gaussian.base_sampler_table, u64(n), u64(num_primes))
                return Node.linear(program(source, sampler_name("ren_random_sample", sample_dtype), args, outs=(0,), threads=n))
            # The kernel uses warp shuffle to combine base samples, so it can't use more
            # than 2^5 threads per coefficient.  Each thread generates 2 base samples.
            if combination.size < 1 or combination.size > 6:
                raise ValueError("Number of merge steps must be between 1 and 6")
            # Block size 128 is usually a decent choice, haven't actually profiled
            block = (1 << (combination.size - 1), 1 << (8 - combination.size))
            validate_chacha_blocks(n * block[0])
            args = (out, key, *montgomery, stream_id, gaussian.base_sampler_table, combination, u64(n), u64(num_primes), u64(combination.size))
            name = sampler_name("ren_random_large_discrete_gaussian", sample_dtype)
            return Node.linear(program(source, name, args, outs=(0,), global_size=((n + block[1] - 1) // block[1],), local_size=block))
        case SparseTernary(h=h):
            validate_chacha_blocks((h + 15) // 16)
            args = (out, key, *montgomery, stream_id, u64(n), u64(num_primes), u64(h))
            return Node.linear(program(source, sampler_name("ren_random_sparse_ternary"), args, outs=(0,), global_size=(1,), local_size=(256,)))
        case Ternary():
            validate_chacha_blocks(n)
            args = (out, key, *montgomery, stream_id, u64(n), u64(num_primes))
            return Node.linear(program(source, sampler_name("ren_random_ternary"), args, outs=(0,), threads=n))
        case UniformBounded(bound=bound):
            if bound >= 1 << 62:
                raise ValueError("CUDA uniform bound must be less than 2^62")
            validate_chacha_blocks(n)
            args = (out, key, *montgomery, stream_id, u64(bound), u64(n), u64(num_primes))
            return Node.linear(program(source, sampler_name("ren_random_uniform_bounded"), args, outs=(0,), threads=n))
        case _:
            raise NotImplementedError(f"Unsupported distribution: {node.arg}")


def _lower_rescale(kernel: Node, out: Node, node: Node) -> Node:
    src_ring, dst_ring = kernel.arg.ring, node.arg
    src_rt, dst_rt = tables.ring(src_ring), tables.ring(dst_ring)
    rescale = tables.rescale(src_ring, dst_ring)
    change = rescale.base_change
    mont = (src_rt.primes, dst_rt.primes, src_rt.mont_p_inv, dst_rt.mont_p_inv)
    factors = (change.inv_src, change.mi_r2_scaled, change.prod_r2_scaled, rescale.inv_prod_mont)
    args: tuple[Node, ...] = (node.src[0], out, u64(src_ring.n), *mont, *rescale.index_tables, *factors)
    if dst_ring.is_quotient_of(src_ring):
        name = "ren_rescale_quotient"
    else:
        name = "ren_rescale_mixed"
        args += (rescale.added_prod_removed_mont, rescale.added_prod_dst_mont)
    name = _tpl(name, src_ring.dtype.name, f"{len(rescale.removed_src_indices)}ULL", f"{len(dst_ring.moduli)}ULL")
    return Node.linear(program(load_kernel("rescale.cu"), name, args, outs=(1,), threads=src_ring.n))


_base_rules = rules([
    (specialized(Op.RESCALE), _lower_rescale),
    (specialized(Op.RANDOM), _lower_random),
])


def call_lowering(arch: str) -> RuleSet:
    ntt = specialized({Op.NTT, Op.INTT})
    return _base_rules + rules([(ntt, partial(_lower_ntt, arch=arch))])
