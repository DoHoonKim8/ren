"""Run DEV=cuda uv run python -m tests.cuda.bench_radix8 for warm, device-only NTT timings."""

import argparse
from contextlib import ExitStack
import csv
from itertools import permutations
from pathlib import Path
from statistics import median

import numpy as np

from ren.backends.cuda import api as cuda
from ren.buffer import Buffer
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes, to_np_dtype
from ren.engine.compile import compile_linear
from ren.engine.realize import call_args, link_linear, resolve_buffer
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ParamArg
from ren.poly import Poly
from ren.ring import Domain
from tests.utils import _ring

MODES = ("handwritten", "generated", "merge")
CASES = ((32, 30, 1), (32, 31, 1), (32, 30, 5), (64, 62, 1), (64, 62, 4), (64, 62, 5), (64, 63, 5))


def batch_graph(stack, gpu, linear, buffers, mode, batch):
    """Build an ordered chain of phase pairs. Both timestamps are recorded inside the graph."""
    with Context(CUDA_NTT=mode):
        calls = link_linear(compile_linear(linear)).src
    names = [call.body.src[0].arg.name for call in calls]
    assert len(names) == 2 and all(("_merge" in name) == (mode == "merge") for name in names), (mode, names)
    assert all(("<" not in name) == (mode == "generated") for name in names), (mode, names)
    kernels = []
    for call in calls:
        prog = gpu.runtime(call.body)
        args = prog.args(call_args(call, lambda node: resolve_buffer(node, buffers)))
        params = cuda.make_kernel_node_params()
        argv = cuda.set_kernel_node_params(params, prog.func, prog.grid, prog.block, args, prog.shared_mem)
        kernels.append((params, args, argv))  # Keep the argument cells alive until CUDA copies them.

    start, stop = (cuda._check(cuda._drv.cuEventCreate(0)) for _ in range(2))
    for event in (start, stop):
        stack.callback(cuda.event_destroy, event)
    graph = cuda.graph_create()
    stack.callback(cuda.graph_destroy, graph)
    last = cuda.graph_add_node(graph, [], cuda.make_event_record_node_params(start))
    for _ in range(batch):
        for params, _, _ in kernels:
            last = cuda.graph_add_node(graph, [last], params)
    cuda.graph_add_node(graph, [last], cuda.make_event_record_node_params(stop))
    executable = cuda.graph_instantiate(graph, gpu.stream)
    stack.callback(cuda.graph_exec_destroy, executable)

    def measure():
        cuda.graph_launch(executable, gpu.stream)
        gpu.synchronize()
        return cuda._check(cuda._drv.cuEventElapsedTime(start, stop)) * 1000 / batch

    return measure


def benchmark(gpu, case, op, opts, csv_out):
    width, bits, k = case
    ring = _ring(65536, [bits] * k, dtype=dtypes.uint32 if width == 32 else dtypes.uint64)
    dtype = to_np_dtype(ring.dtype)
    seed = 2027 + int(op is Op.INTT)
    q = np.asarray(ring.moduli, dtype=dtype)[:, None]
    x = np.random.default_rng(seed).integers(0, q, (k, ring.n), dtype=dtype)
    raw = x.tobytes()
    ref = Poly.frombytes(raw, ring=ring, domain=Domain.NTT if op is Op.INTT else Domain.COEFF, device="c").realize()
    expected = (ref.intt() if op is Op.INTT else ref.ntt()).realize().tobytes()
    src, dst = (Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, gpu.device)) for i in (0, 1))
    body = Node.sink(dst.store(Node(op, ring.dtype, (src,)))).replace(arg=KernelInfo(gpu.device, ring))
    linear = Node.linear(body.call(src, dst))
    buffers = [Buffer(gpu.device, ring.nbytes).allocate() for _ in range(2)]
    buffers[0].copyin(memoryview(raw))
    times = {mode: [] for mode in MODES}
    with ExitStack() as stack:
        run = {m: batch_graph(stack, gpu, linear, buffers, m, opts.batch) for m in MODES}
        for mode in MODES:
            buffers[1].copyin(memoryview(b"\xff" * ring.nbytes))
            run[mode]()
            assert bytes(buffers[1].as_buffer()) == expected, (mode, case, op, "C mismatch")
            assert bytes(buffers[0].as_buffer()) == raw, (mode, case, op, "input modified")
        orders = list(permutations(MODES))
        for i in range(-opts.warmup, opts.samples):
            for position, mode in enumerate(orders[i % len(orders)]):
                us = run[mode]()
                if i >= 0:
                    times[mode].append(us)
                    csv_out.writerow((gpu.arch, ring.n, width, bits, k, op.name, seed, opts.batch, i, position, mode, us))
    timings = "  ".join(f"{median(times[m]):9.3f}" for m in MODES)
    ratio = median(times["generated"]) / median(times["handwritten"])
    print(f"u{width} p{bits} K={k} {op.name:4}  {timings}  {ratio:6.3f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description="N=65536 CUDA graph batch timing with byte-for-byte C checks")
    parser.add_argument("--samples", type=int, default=30, help="samples per mode, preferably a multiple of six")
    parser.add_argument("--batch", type=int, default=64, help="full two-phase transforms per graph")
    parser.add_argument("--warmup", type=int, default=6, help="untimed batch rounds")
    parser.add_argument("--output", type=Path, default=Path("radix8-samples.csv"))
    opts = parser.parse_args()
    if opts.samples < 1 or opts.batch < 1 or opts.warmup < 0:
        parser.error("samples and batch must be positive and warmup must be nonnegative")
    gpu = Device["cuda:0"]
    print(f"{gpu.arch}, median µs per transform, N=65536, warm device buffers")
    print("case                " + "  ".join(f"{m:>9s}" for m in MODES) + "   gen/hand")
    with opts.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("arch N word_bits prime_bits K op seed batch sample position mode us".split())
        for case in CASES:
            for op in (Op.NTT, Op.INTT):
                benchmark(gpu, case, op, opts, writer)
                file.flush()


if __name__ == "__main__":
    main()
