"""Fuse 512-value radix-8 rows with the pointwise kernel between them."""

from functools import cache

from ren import tables
from ren.backends.cuda.fusion import _conversion, _uses
from ren.backends.cuda.kernels import load_kernel
from ren.backends.cuda.lowering import _lower_ntt
from ren.backends.cuda.renderer import CUDARenderer
from ren.backends.lowering import program
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import lower_kernel
from ren.engine.pattern import pat, rules
from ren.ir import Node, Op
from ren.ir.call import get_output_slots, kernel_params
from ren.renderer.cstyle import CStyleRenderer
from ren.ring import Domain


class _Tile(CStyleRenderer):
    """Keep the scalar IR and replace only accesses to rows produced or consumed in shared memory."""

    def __init__(self, forward: tuple[int, ...], stream: tuple[int, ...], inverse: tuple[int, ...]):
        def read(buf, values):
            if buf.arg.slot in forward:
                return f"shared[{forward.index(buf.arg.slot) * 512} + lane]"
            if buf.arg.slot in stream:
                return f"__ldcs(&{values[buf]}[idx])"
            return f"{values[buf]}[idx]"

        def write(buf, value, values):
            return f"results[{inverse.index(buf.arg.slot) * 512} + lane] = {values[value]};"

        load = rules([(pat.buf(Op.PARAM).index(pat(Op.GIDX)).load(), read)])
        store = rules([(pat.buf(Op.PARAM).index(pat(Op.GIDX)).store(pat.value), write)])
        self._rules = (load + store if inverse else load) + CUDARenderer._rules


def _select(slots: tuple[int, ...], groups: int) -> str:
    # The final batch can be short. Inactive groups still participate in all barriers.
    choices = [f"buf{s} + base" for s in slots]
    default = choices.pop() if len(slots) == groups else "nullptr"
    return " : ".join([*(f"digit == {i} ? {expr}" for i, expr in enumerate(choices)), default])


@cache
def _source(body: Node, forward: tuple[int, ...], inverse: tuple[int, ...], stream: tuple[int, ...], groups: int):
    lowered = lower_kernel(body, CUDARenderer.supported_dtypes)
    nodes = tuple(lowered.toposort())
    params = kernel_params(nodes)
    ordered = (*params, *(n for n in nodes if n.op is not Op.PARAM))
    arrays, signature, lines = _Tile(forward, stream, inverse).render_body(ordered)
    constants = [f"__device__ constexpr {decl}" for decl in arrays]
    if not groups:
        # Control with the same streaming reads, without fusing either transform.
        name = "ren_stream_weights"
        return name, "\n".join([
            '#include "common.cuh"',
            *constants,
            f'extern "C" __global__ void {name}({signature}) {{',
            "const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;",
            f"if (idx >= {body.arg.ring.storage_size}ULL) return;",
            *lines,
            "}",
        ])

    args = [signature, "const unsigned *primes", "const unsigned *pinvs"]
    pre = [
        "extern __shared__ __align__(16) unsigned shared[];",
        "const int tid = threadIdx.x, digit = threadIdx.y, prime = blockIdx.z;",
        "const unsigned base = (prime << 16) + blockIdx.y * 512;",
        "const unsigned q = primes[prime], pinv = pinvs[prime];",
    ]
    post = []
    if forward:
        args.append("const unsigned *roots")
        pointers = [_select(forward[j : j + groups], groups) for j in range(0, len(forward), groups)]
        pre += [
            f"const unsigned *sources[] = {{{', '.join(pointers)}}};",
            "ren_forward_rows(sources, shared, roots + (prime << 16), q, pinv);",
            "__syncthreads();",
        ]
    if inverse:
        args.append("const unsigned *inv")
        width = ((len(forward) + groups - 1) // groups) * groups
        pre.append(f"unsigned *results = shared + {width * 512};")
        post += ["__syncthreads();", f"ren_inverse_row(results + digit*512, {_select(inverse, groups)}, inv + (prime << 16), q, pinv);"]
    name = "ren_fused_" + ("ntt_" if forward else "") + "dot" + ("_intt" if inverse else "")
    return name, "\n".join([
        load_kernel("ntt.cu"),
        load_kernel("ntt_fused.cu"),
        *constants,
        f'extern "C" __launch_bounds__({groups * 64}) __global__ void {name}({", ".join(args)}) {{',
        *pre,
        "#pragma unroll",
        f"for (unsigned lane = digit*64 + tid; lane < 512; lane += {groups * 64}) {{",
        "const unsigned long long idx = base + lane;",
        *lines,
        "}",
        *post,
        "}",
    ])


def _phase(nt: Node, index: int) -> Node:
    """Keep the column phase at the original transform position, with its original buffers."""
    value = nt.body.src[0].src[1].replace(src=(nt.inputs[1],))
    return _lower_ntt(nt.body, nt.inputs[0], value, arch="sm_120").src[index]


def _transforms(calls, uses, i, op, slots):
    """Map a pointwise argument to the unique transform sharing its private, whole allocation."""
    c = calls[i]
    for slot in slots:
        tmp = c.inputs[slot]
        if tmp.op is not Op.ALLOC or len(uses[tmp]) != 2:
            continue
        first, last = uses[tmp]
        j = first if op is Op.NTT else last
        if first == last or i == j:
            continue
        nt = calls[j]
        if not _conversion(nt, op) or nt.device != c.device or nt.body.arg.ring != c.body.arg.ring:
            continue
        out, src = nt.inputs
        if op is Op.NTT:
            if out is tmp:
                yield slot, j
        elif src is tmp and out.op is Op.ALLOC and uses[out][0] == j:
            # Writing phase zero earlier is safe only for a fresh destination.
            yield slot, j


def schedule_rows(linear: Node, *, fuse: bool, streaming: bool, triple: bool = True) -> Node:
    """Fuse a complete set of inverse rows, compatible forward rows, or both around a scalar kernel."""
    uses = _uses(linear)
    calls = list(linear.src)
    for i, call in enumerate(calls):
        body = call.body
        if body.op is not Op.SINK or body.arg.domain is not Domain.NTT or not Device.is_cuda(call.device):
            continue
        ring = body.arg.ring
        if not ring or ring.n != 65536 or ring.dtype != dtypes.uint32:
            continue
        if not all(s.op is Op.STORE and s.src[0].op is Op.INDEX and s.src[0].src[0].op is Op.PARAM for s in body.src):
            continue
        nodes = tuple(body.toposort())
        if any(n.op in {Op.AFTER, Op.RANGE, Op.BUFFER} for n in nodes):
            continue
        # A fused block owns a complete row. Keep partial slices on their original launch.
        if {n for n in nodes if n.op is Op.GIDX} != {Node.gidx(ring.storage_size)}:
            continue
        if tuple(n.arg.slot for n in kernel_params(nodes)) != tuple(range(len(call.inputs))):
            continue
        outputs = get_output_slots(body)
        if len(set(outputs)) != len(body.src):
            continue
        inputs = list(call.inputs)
        direct = all(n.op is not Op.LOAD or n.src[0].src[1].op is Op.GIDX for n in nodes)
        stream = tuple(s for s, x in enumerate(inputs) if streaming and x.storage_base.op is Op.BUFFER and s not in outputs)
        inverse, forward = {}, {}
        if fuse and len(outputs) <= 8 and all(s.src[0].src[1].op is Op.GIDX for s in body.src):
            inverse = dict(_transforms(calls, uses, i, Op.INTT, outputs))
            if len(inverse) != len(outputs):
                inverse.clear()
        # Larger output tiles increased full bootstrap latency on sm_120.
        if fuse and direct and (triple if inverse else len(outputs) <= 10):
            forward = dict(_transforms(calls, uses, i, Op.NTT, range(len(inputs))))
            if len(forward) > (2 * len(inverse) if inverse else 12):
                forward.clear()

        if not (inverse or forward):
            if stream and direct and len(outputs) > 1:
                name, src = _source(body, (), (), stream, 0)
                calls[i] = program(src, name, inputs, outs=outputs, threads=ring.storage_size)
            continue

        # One 64-thread group per inverse, at most two forward rows per group.
        # This keeps the block at <=512 threads and shared memory at <=48 KiB.
        groups = len(inverse) or (len(forward) + 1) // 2
        width = ((len(forward) + groups - 1) // groups) * groups
        rt = tables.ring(ring)
        extra = [rt.primes, rt.mont_p_inv]
        if forward:
            extra.append(rt.ntt_psis)
            for j in forward.values():
                calls[j] = _phase(calls[j], 0)
        if inverse:
            extra.append(rt.ntt_psis_inv)
            for s, j in inverse.items():
                inputs[s] = calls[j].inputs[0]
                calls[j] = _phase(calls[j], 1)
        name, src = _source(body, tuple(forward), tuple(inverse), stream, groups)
        calls[i] = program(
            src,
            name,
            (*inputs, *extra),
            outs=outputs,
            global_size=(1, 128, len(ring.moduli)),
            local_size=(64, groups),
            shared_mem=2048 * (width + len(inverse)),
        )
    return linear.replace(src=tuple(calls))
