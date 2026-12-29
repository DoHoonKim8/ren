"""Compare complete Cheddar-40 bootstrap replays on one idle CUDA GPU.

DEV=cuda uv run --locked python -m experiments.bench_rescale_bconv
Each mode captures its own plan using the same keys and ciphertext. Setup
includes the first invocation and can benefit from earlier compiler cache hits.
Only synchronized replay wall times enter the latency comparison. A single
input checks schedule equivalence but cannot certify bootstrap precision.
"""

import argparse
import csv
from itertools import permutations
from math import prod
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from ren import context, jit
from ren.bigfloat import BigFloat
from ren.ckks import BootstrappingParams, CKKSLevel, CKKSParams, bootstrap, decode, decrypt, encode, encrypt, keygen
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Op


def cheddar40() -> CKKSParams:
    """Moduli and levels from scale-snu/cheddar-fhe at 8df8b26, parameters/bootparam_40.json."""
    # fmt: off
    terminal = (30539777, 37224449, 33292289, 32899073)
    main = (
        974258177, 1081212929, 1196556289, 993263617, 989986817, 1074266113, 1168900097, 1010565121,
        957349889, 1073872897, 1209139201, 994705409, 998244353, 1073479681, 1158676481, 1016463361,
        964558849, 1071513601, 1193803777, 1004535809, 980156417, 1070727169, 1175584769, 485621761,
        598081537, 498597889, 576716801, 471072769, 610926593, 486408193, 580780033, 483131393, 604635137,
        494534657, 572915713, 478937089, 608698369, 492175361, 584581121, 1068236801, 1065484289, 1064697857, 1083703297,
    )
    ks = (
        2147352577, 2146959361, 2146041857, 2144468993, 2142502913, 2135818241,
        2135162881, 2135031809, 2134638593, 2132279297, 2130706433, 2130444289,
    )
    config = (
        (0, 2), (3, 0), (1, 4), (4, 2), (7, 0), (5, 4), (8, 2), (11, 0), (9, 4), (12, 2),
        (15, 0), (13, 4), (16, 2), (19, 0), (17, 4), (20, 2), (23, 0), (25, 0), (27, 0), (29, 0),
        (31, 0), (33, 0), (35, 0), (37, 0), (39, 0), (41, 0), (43, 0), (43, 2), (43, 4),
    )
    # fmt: on
    levels = []
    scale = BigFloat(2) ** 40
    for main_count, terminal_count in config:
        moduli = (*reversed(terminal[:terminal_count]), *main[:main_count])
        if levels:
            previous = levels[-1].moduli
            removed = prod(q for q in moduli if q not in previous)
            added = prod(q for q in previous if q not in moduli)
            scale = (scale * removed / added).sqrt()
        levels.append(CKKSLevel(moduli, scale))
    return CKKSParams.from_levels(
        n=65536,
        dtype=dtypes.uint32,
        levels=levels,
        ks_primes=ks,
        ks_digit_sizes=(12, 12, 12, 11),
        log_range=0,
        boot_params=BootstrappingParams(
            cts_depth=4, stc_depth=3, exp_degree=48, squaring_count=2, failure_probability=2**-64, sparse_encapsulation_weight=32
        ),
        bootstrap_base_level=CKKSLevel(levels[0].moduli, BigFloat(prod(levels[0].moduli)) / 32),
        security=128,
    )


_MODES = ("A", "single", "partitioned", "both")


def _check(result, expected, level, limit):
    if result.level != level:
        raise RuntimeError(f"Bootstrap returned level {result.level}, expected {level}")
    error = float(np.max(np.abs(np.asarray(decode(decrypt(result))) - expected)))
    if not np.isfinite(error) or (limit is not None and error > limit):
        raise RuntimeError(f"Invalid bootstrap max_abs_error={error:.9g}, limit={limit}")
    return (result.a.tobytes(), result.b.tobytes()), error


def _measure(runs, ct, args, sync):
    # Every complete cycle covers all positions and within-round predecessors.
    orders = list(permutations(runs))
    rng = Random(3001)
    times = {mode: np.empty(args.samples) for mode in runs}
    sync()
    for count, record in ((args.warmups, False), (args.samples, True)):
        for i in range(count):
            if i % len(orders) == 0:
                rng.shuffle(orders)
            for mode in orders[i % len(orders)]:
                with Context(RESCALE_BCONV=mode):
                    start = perf_counter()
                    runs[mode](ct)
                    sync()
                    elapsed = perf_counter() - start
                if record:
                    times[mode][i] = elapsed * 1e3
    return times


def _compare(params, args):
    rng = np.random.default_rng(3000)
    real, imag = rng.uniform(-0.7, 0.7, (2, params.slot_count))
    ct = encrypt(encode(real + 1j * imag, msg_bound=1, level=0)).realize()
    expected = np.asarray(decode(decrypt(ct)))
    sync = Device.default.synchronize
    runs = {}
    reference = None

    def verify(mode, result):
        # Validation always uses the baseline lowering, outside the timed region.
        nonlocal reference
        data, error = _check(result, expected, params.bootstrap_output_level, args.max_abs_error)
        if reference is None:
            reference = data
        elif data != reference:
            raise RuntimeError(f"{_MODES[mode]} ciphertext bytes differ from the first A result")
        return error

    for mode in dict.fromkeys([0, *args.modes]):
        run = jit(lambda x: bootstrap(x, log_bound=0), prune=True)
        sync()
        with Context(RESCALE_BCONV=mode):
            start = perf_counter()
            result = run(ct)
            sync()
            setup = perf_counter() - start
        (plan,) = run._plans.values()
        if plan.runner is None:
            raise RuntimeError("CUDA graph replay is required")
        fused = sum(c.body.op is Op.PROGRAM and c.body.src[0].arg.name.startswith("ren_fused_rescale_bconv") for c in plan.linear.src)
        if bool(fused) != bool(mode):
            raise RuntimeError(f"Unexpected fused kernel count {fused} for mode {mode}")
        error = verify(mode, result)
        del result
        with Context(RESCALE_BCONV=mode):
            result = run(ct)
        verify(mode, result)
        del result
        print(f"  mode={mode} {_MODES[mode]} setup+first={setup:.3f}s fused={fused}/{len(plan.linear.src)} max_abs_error={error:.9g}", flush=True)
        runs[mode] = run

    times = _measure(runs, ct, args, sync)
    for mode, run in runs.items():
        with Context(RESCALE_BCONV=mode):
            result = run(ct)
        verify(mode, result)
        del result
    print(f"All ciphertext bytes match A before and after timing, level={params.bootstrap_output_level}")
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["round", *(f"{_MODES[m]}_ms" for m in runs)])
            writer.writerows((i, *(times[m][i] for m in runs)) for i in range(args.samples))
    print("Bootstrap replay (ms). Positive paired A - mode means lower latency.")
    for mode, samples in times.items():
        q1, med, q3 = np.percentile(samples, [25, 50, 75])
        d1, d, d3 = np.percentile(times[0] - samples, [25, 50, 75])
        print(f"  {_MODES[mode]} median={med:.4f} IQR=[{q1:.4f},{q3:.4f}] paired A - mode median={d:+.4f} IQR=[{d1:+.4f},{d3:+.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes", type=int, choices=range(4), nargs="+", default=[0, 1, 2, 3], help="0 baseline (always run), 1 single, 2 partitioned, 3 both"
    )
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--samples", type=int, default=48, help="Rounds per mode, use multiples of 24 for fully balanced four-mode order")
    parser.add_argument("--max-abs-error", type=float, help="Optional hard limit on the maximum slot error (default: report only)")
    parser.add_argument("--csv", type=Path, help="Save validated paired replay samples to a new file")
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0:
        parser.error("samples must be positive and warmups nonnegative")
    if args.max_abs_error is not None and (not np.isfinite(args.max_abs_error) or args.max_abs_error < 0):
        parser.error("--max-abs-error must be finite and nonnegative")
    if args.csv and args.csv.exists():
        parser.error("--csv requires a new file")
    device = Device.DEFAULT
    if not Device.is_cuda(device):
        parser.error("A CUDA GPU and NVRTC are required")
    from ren.backends.cuda import api as cuda

    gpu = Device[device]
    status, name = cuda._drv.cuDeviceGetName(256, gpu.cu_device)
    model = name.split(b"\0", 1)[0].decode() if status == cuda._drv.CUresult.CUDA_SUCCESS else "unknown GPU"
    print(f"{device} {model} {gpu.arch}, {gpu.sm_count} SMs, CCACHE={context.CCACHE.value}, DOT_TILE=16, Cheddar 40-bit N=65536")
    print(f"{args.warmups} warmups, {args.samples} samples per mode, max_abs_error limit={args.max_abs_error}", flush=True)
    params = cheddar40()
    # Keep the original BConv lowering when installed alongside the earlier experiment.
    extra = {"BCONV_SCHEDULE": 0} if hasattr(context, "BCONV_SCHEDULE") else {}
    with Context(GRAPH=1, DOT_TILE=16, RESCALE_BCONV=0, **extra):
        keys = keygen(params, hoist_bootstrap_rotations=True).realize()
        with keys.context() as ctx:
            ctx.precompute_bootstrap(log_bound=0)
            _compare(params, args)


if __name__ == "__main__":
    main()
