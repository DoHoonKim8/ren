from ren.backends.lowering import program, specialized, u64
from ren.dtype import dtype_word_bits
from ren.engine.pattern import rules
from ren.ir import Node, Op
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.random import validate_chacha_blocks
from ren.ring import RingSpec
from ren import tables

from .kernels import load_kernel


def _source(ring: RingSpec, filename: str, **sizes: int) -> tuple[str, str]:
    """Specialize a kernel file once per coefficient type and shape.

    NTT and INTT share one source so the compiler builds one library.
    The exporter deduplicates by source, so equal names must produce identical code.
    """
    tag = f"u{dtype_word_bits(ring.dtype)}"
    shape = {"REN_N": ring.n, "REN_NUM_PRIMES": len(ring.moduli), **sizes}
    suffix = "_".join((tag, *map(str, shape.values())))
    defines = {
        "coeff_t": ring.dtype.name,
        **{key: f"{value}ULL" for key, value in shape.items()},
        **{op: f"{op}_{tag}" for op in ("mont_mul", "mod_add", "mod_sub")},
    }
    source = "\n".join([
        load_kernel("modarith.h"),
        f"#define REN_NAME(name) name##_{suffix}",
        *(f"#define {k} {v}" for k, v in defines.items()),
        load_kernel(filename),
        "#undef REN_NAME",
        *(f"#undef {k}" for k in defines),
    ])
    return source, suffix


def _lower_ntt(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    rt = tables.ring(ring)
    source, suffix = _source(ring, "ntt.c")
    factors = (rt.ntt_psis,) if node.op is Op.NTT else (rt.ntt_psis_inv, rt.n_inv)
    args = (node.src[0], out, rt.primes, rt.mont_p_inv, *factors)
    return Node.linear(program(source, f"{node.op.name.lower()}_{suffix}", args, outs=(1,)))


def _lower_random(kernel: Node, out: Node, node: Node) -> Node:
    ring = kernel.arg.ring
    key, stream_id = node.src
    rt = tables.ring(ring)
    source, suffix = _source(ring, "random.c")
    source = load_kernel("random.h") + "\n" + source

    def launch(sampler: str, *args: Node) -> Node:
        return Node.linear(program(source, f"random_{sampler}_{suffix}", (out, key, *args), outs=(0,)))

    if isinstance(node.arg, UniformModQ):
        validate_chacha_blocks(ring.storage_size)
        return launch("uniform_mod_q", rt.primes, stream_id)

    montgomery = (rt.primes, rt.mont_p_inv, rt.mont_r2)
    match node.arg:
        case SparseTernary(h=h):
            validate_chacha_blocks((h + 15) // 16)
            return launch("sparse_ternary", *montgomery, stream_id, u64(h))
        case Ternary():
            validate_chacha_blocks(ring.n)
            return launch("ternary", *montgomery, stream_id)
        case UniformBounded(bound=bound):
            if bound >= 1 << 63:
                raise ValueError("C uniform bound must be less than 2^63")
            validate_chacha_blocks(ring.n)
            return launch("uniform_bounded", *montgomery, stream_id, u64(bound))
        case DiscreteGaussian(stdev=stdev):
            gaussian = tables.discrete_gaussian(stdev)
            combination = gaussian.sample_combination_table
            num_z = 1 if combination is None else combination.size
            validate_chacha_blocks(ring.n << (num_z - 1))
            sample_bits = dtype_word_bits(gaussian.base_sample_dtype)
            gaussian_source, shape = _source(ring, "random_gaussian.c", REN_SAMPLE_BITS=sample_bits, REN_NUM_Z=num_z)
            gaussian_source = load_kernel("random.h") + "\n" + gaussian_source
            args = (out, key, *montgomery, stream_id, gaussian.base_sampler_table)
            if combination is None:
                return Node.linear(program(gaussian_source, f"random_gaussian_{shape}", args, outs=(0,)))
            return Node.linear(program(gaussian_source, f"random_large_gaussian_{shape}", (*args, combination), outs=(0,)))
        case _:
            raise NotImplementedError(f"Unsupported distribution: {node.arg}")


def _lower_rescale(kernel: Node, out: Node, node: Node) -> Node:
    src, dst = kernel.arg.ring, node.arg
    rescale = tables.rescale(src, dst)
    removed_rt, dst_rt = tables.ring(rescale.removed), tables.ring(dst)
    source, suffix = _source(dst, "rescale.c", REN_NUM_REMOVED=len(rescale.removed.moduli))
    removed_indices, dst_indices = rescale.index_tables
    removed = (removed_indices, removed_rt.primes, removed_rt.mont_p_inv, removed_rt.crt_inverses)
    kept = (dst_rt.primes, dst_rt.mont_p_inv, dst_rt.mont_r2, dst_indices)
    factors = (rescale.added_prod_dst_mont, rescale.base_change.prod_r2_scaled, rescale.inv_prod_mont)
    args = (node.src[0], out, *removed, rescale.added_prod_removed_mont, *kept, *factors)
    return Node.linear(program(source, f"rescale_{suffix}", args, outs=(1,)))


call_lowering = rules([
    (specialized({Op.NTT, Op.INTT}), _lower_ntt),
    (specialized(Op.RESCALE), _lower_rescale),
    (specialized(Op.RANDOM), _lower_random),
])
