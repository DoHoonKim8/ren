"""Compare CUDA graph schedules for the same Cheddar-40 bootstrap.

DEV=cuda uv run --locked python -m experiments.bench_fusion --inputs 4 --warmups 8 --samples 96
Use --shapes for the add-one and leave-one-out study. Setup, verification and
decryption are outside timing. Every replay allocates its normal JIT outputs.
"""

import argparse
import csv
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ren import jit
from ren.backends.cuda.fusion import fuse_permutations, fuse_transform_views, schedule_fusion
from ren.backends.cuda.ntt_fusion import schedule_rows
from ren.backends.cuda.rescale_bconv import fuse_rescale_bconv
from ren.backends.cuda.rescale_fusion import fuse_rescales
from ren.ckks import bootstrap, decode, decrypt, encode, encrypt, keygen
from ren.context import Context
from ren.device import Device
from ren.ir import Node, Op

from .bench_rescale_bconv import _check, cheddar40


class Experiment(jit):
    """Apply a schedule to private allocations after JIT capture, before lowering and memory planning."""

    transform: Callable[[Node], Node]

    def capture(self, args, kwargs, input_count):
        linear, result, params = super().capture(args, kwargs, input_count)
        return self.transform(linear), result, params


def _control(linear: Node, *, arithmetic: bool, streaming: bool) -> Node:
    if arithmetic:
        linear = fuse_rescales(linear, standalone=True, chain=False)
    if streaming:
        linear = schedule_rows(linear, fuse=False, streaming=True)
    return linear


def _plans(short):
    # Independent JIT instances are essential. The schedule is fixed at first capture.
    yield "base", None, 0
    if not short:
        yield "prior", lambda x: fuse_rescale_bconv(x, 3), None
        yield "arithmetic", lambda x: _control(x, arithmetic=True, streaming=False), 0
        yield "streaming", lambda x: _control(x, arithmetic=False, streaming=True), 0
        yield "two_stage", lambda x: schedule_fusion(x, tuned=False, triple=False), None
    yield "control", lambda x: _control(x, arithmetic=True, streaming=True), 0
    yield "fusion", None, None
    yield "tuned", None, None


def _fusion_control(linear: Node) -> Node:
    """Use the same specialized rescale arithmetic as mode 1, keeping every call separate."""

    def is_rescale(c):
        return c.body.op is Op.SINK and len(c.body.src) == 1 and c.body.src[0].src[1].op is Op.RESCALE

    fused = schedule_fusion(linear, tuned=False)
    retained = {c.inputs[0] for c in fused.src if is_rescale(c)}
    calls = []
    for c in linear.src:
        if is_rescale(c) and c.inputs[0] not in retained:
            (c,) = fuse_rescales(Node.linear(c), standalone=True, chain=False).src
        calls.append(c)
    return linear.replace(src=tuple(calls))


def _components():
    def reuse(linear):
        return fuse_permutations(fuse_transform_views(linear))

    def rows(linear):
        return schedule_rows(reuse(linear), fuse=True, streaming=False)

    yield "base", None, 0
    yield "scatter", fuse_permutations, 0
    yield "reuse_scatter", reuse, 0
    yield "rows", rows, 0
    yield "rows_prior", lambda x: rows(fuse_rescale_bconv(x, 3)), None
    yield "fusion_control", _fusion_control, 0
    yield "fusion", None, None
    yield "tuned", None, None


def _shape_plans():
    shapes = Counter()

    def discover(linear):
        def count(shape):
            shapes[shape] += 1
            return False

        return fuse_rescale_bconv(linear, 3, select=count)

    yield "base", discover, 0
    total = shapes.total()
    if total == 0:
        raise RuntimeError("No rescale to BConv candidates")
    yield "all", lambda linear: fuse_rescale_bconv(linear, 3), total
    for shape, count in sorted(shapes.items()):
        yield f"add_{shape}", lambda linear, s=shape: fuse_rescale_bconv(linear, 3, select=lambda k: k == s), count
        yield f"omit_{shape}", lambda linear, s=shape: fuse_rescale_bconv(linear, 3, select=lambda k: k != s), total - count


def _orders(names, rounds, seed):
    # Williams design. Each full even block balances positions and ordered predecessor pairs.
    rng = Random(seed)
    n = len(names)
    offsets = [i // 2 if i % 2 == 0 else n - (i + 1) // 2 for i in range(n)]
    while rounds > 0:
        rng.shuffle(names)
        block = [[names[(x + start) % n] for x in offsets] for start in range(n)]
        if n % 2:
            block += [order[::-1] for order in block]
        rng.shuffle(block)
        yield from block[:rounds]
        rounds -= len(block)


def _input(params, rng):
    r, i = rng.uniform(-0.7, 0.7, (2, params.slot_count))
    ct = encrypt(encode(r + 1j * i, msg_bound=1, level=0)).realize()
    return ct, np.asarray(decode(decrypt(ct)))


def compare(params, args, plans):
    rng = np.random.default_rng(args.seed)
    inputs = [_input(params, rng) for _ in range(args.inputs)]
    sync = Device.default.synchronize
    runs = {}
    reference = {}
    counts = {}

    def verify(name, result, j):
        data, error = _check(result, inputs[j][1], params.bootstrap_output_level, args.max_abs_error)
        if name == "base" and j not in reference:
            reference[j] = data
            print(f"input={j} level={result.level} max_abs_error={error:.9g}", flush=True)
        if data != reference[j]:
            raise RuntimeError(f"{name} input {j} ciphertext differs from base")

    for name, transform, expected in plans:
        mode = {"fusion": 1, "tuned": 2}.get(name, 0)
        run = Experiment(lambda x: bootstrap(x, log_bound=0), prune=True)
        run.transform = transform if transform is not None else lambda x: x
        sync()
        with Context(CUDA_FUSION=mode):
            start = perf_counter()
            result = run(inputs[0][0])
            sync()
            setup = perf_counter() - start
        (plan,) = run._plans.values()
        if plan.runner is None:
            raise RuntimeError("CUDA Graph required")
        kernels = Counter(c.body.src[0].arg.name.split("<")[0] for c in plan.linear.src if c.body.op is Op.PROGRAM)
        counts[name] = len(plan.linear.src)
        fused = {k: v for k, v in kernels.items() if k.startswith(("ren_fused", "ren_specialized", "ren_stream"))}
        if mode and (not kernels["ren_fused_ntt_dot_intt"] or not kernels["ren_fused_rescale_bconv"]):
            raise RuntimeError("Expected transform and rescale fusions")
        if name in {"control", "fusion_control", "arithmetic", "streaming"} and counts[name] != counts["base"]:
            raise RuntimeError("Control changed the kernel count")
        if expected is not None and kernels["ren_fused_rescale_bconv"] != expected:
            raise RuntimeError(f"Expected {expected} fusions in {name}, got {fused}")
        print(f"{name} setup+first={setup:.3f}s kernels={counts[name]} {fused}", flush=True)
        verify(name, result, 0)
        del result
        for j, (ct, _) in enumerate(inputs):
            verify(name, run(ct), j)
        runs[name] = run

    times = {name: np.empty(args.samples) for name in runs}
    orders = list(_orders(list(runs), args.samples, args.seed + 1))
    sync()
    for record, sequence in [(False, _orders(list(runs), args.warmups, args.seed + 2)), (True, orders)]:
        for i, order in enumerate(sequence):
            ct = inputs[i % len(inputs)][0]
            for name in order:
                run = runs[name]
                start = perf_counter()
                run(ct)
                sync()
                elapsed = perf_counter() - start
                if record:
                    times[name][i] = elapsed * 1e3
    for name, run in runs.items():
        for j, (ct, _) in enumerate(inputs):
            verify(name, run(ct), j)
    print("All output ciphertexts match base byte for byte before and after timing.")
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["round", "input", "position", "schedule", "kernels", "ms"])
            for i, order in enumerate(orders):
                for pos, name in enumerate(order):
                    writer.writerow([i, i % len(inputs), pos, name, counts[name], times[name][i]])
    for name, samples in times.items():
        q1, med, q3 = np.percentile(samples, [25, 50, 75])
        change = 100 * (1 - med / np.median(times["base"]))
        diff = samples - times["all"] if name.startswith("omit_") else times["base"] - samples
        d1, d, d3 = np.percentile(diff * 1e3, [25, 50, 75])
        print(f"{name} {med:.4f} ms [{q1:.4f},{q3:.4f}] {change:+.2f}% paired saving {d:+.1f} us [{d1:+.1f},{d3:+.1f}]")
    for ref, candidate in [("prior", "fusion"), ("prior", "tuned"), ("fusion_control", "fusion"), ("control", "tuned")]:
        if ref in times and candidate in times:
            reduction = 100 * (1 - np.median(times[candidate]) / np.median(times[ref]))
            print(f"{candidate} latency reduction vs {ref} {reduction:+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--shapes", action="store_true")
    study.add_argument("--components", action="store_true", help="Isolate the effects of transform, permutation and rescale fusion")
    study.add_argument("--short", action="store_true", help="Run the base, control, fusion and tuned schedules")
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--samples", type=int, default=56)
    parser.add_argument("--inputs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--max-abs-error", type=float)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0 or args.inputs < 1:
        parser.error("samples and inputs must be positive, warmups nonnegative")
    if args.max_abs_error is not None and (not np.isfinite(args.max_abs_error) or args.max_abs_error < 0):
        parser.error("invalid maximum error")
    if args.csv and args.csv.exists():
        parser.error("choose a new CSV file")
    if not Device.is_cuda(Device.DEFAULT):
        parser.error("CUDA required")
    from ren.backends.cuda.backend import CUDABackend

    gpu = Device.default
    if not isinstance(gpu, CUDABackend) or gpu.arch != "sm_120":
        parser.error("The experimental schedule targets sm_120")
    print(f"{Device.DEFAULT} {gpu.arch} SMs={gpu.sm_count} Cheddar-40 N=65536 DOT_TILE=16 {args}", flush=True)
    params = cheddar40()
    with Context(GRAPH=1, DOT_TILE=16, RESCALE_BCONV=0, CUDA_FUSION=0, BCONV_SCHEDULE=0):
        keys = keygen(params, hoist_bootstrap_rotations=True).realize()
        with keys.context() as ctx:
            ctx.precompute_bootstrap(log_bound=0)
            plans = _shape_plans() if args.shapes else _components() if args.components else _plans(args.short)
            compare(params, args, plans)


if __name__ == "__main__":
    main()
