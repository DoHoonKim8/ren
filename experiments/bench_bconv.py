"""Run on an idle CUDA device with DEV=cuda uv run python -m experiments.bench_bconv.

Use Cheddar's 40-bit modulus schedule and REN's current bootstrap. This compares
lowerings on one checkout. Absolute times are not comparable with a different
implementation of EvalMod or different transform scheduling. Setup includes
compilation and graph creation and can benefit from earlier cache hits. The
bootstrap gate checks a single input for gross error and requires byte-for-byte
agreement between schedules. It does not certify bootstrap precision.
"""

import argparse
from itertools import permutations
from math import prod
from statistics import median
from time import perf_counter

import numpy as np

from ren import jit
from ren.bigfloat import BigFloat
from ren.ckks import BootstrappingParams, CKKSLevel, CKKSParams, bootstrap, decode, decrypt, encode, encrypt, keygen
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.realize import link_linear, make_graph
from ren.ir import Op
from ren.poly import Poly
from ren.ring import RingSpec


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


_VARIANTS = (("A", "ren_kernel_to_ring"), ("B", "ren_bconv_split"), ("B-shared", "ren_bconv_shared"))
_COPIES = 64


def _micro(params, input_limbs):
    source = Poly.uniform(params.highest_ring[:input_limbs]).realize()
    dst = RingSpec(params.n, params.ks_primes + params.highest_ring.moduli, params.dtype)

    def prepare():
        output = source.lift_to_ring(dst)
        body, bindings = output.export()
        linear = link_linear(Poly.compile(body), bindings)
        if len(linear.src) != 1:
            raise RuntimeError("Expected one BConv launch")
        # A write-after-write dependency serializes the 64 kernels in the graph.
        graph = make_graph(linear.replace(src=linear.src * _COPIES), [])
        if graph is None:
            raise RuntimeError("BConv requires CUDA graph replay")

        def replay():
            graph([])
            return output

        return linear, replay

    return prepare, lambda result: result.tobytes()


def _bootstrap(params):
    rng = np.random.default_rng(3000)
    real, imag = rng.uniform(-0.7, 0.7, (2, params.slot_count))
    ct = encrypt(encode(real + 1j * imag, msg_bound=1, level=0)).realize()
    expected = np.asarray(decode(decrypt(ct)))

    def prepare():
        run = jit(lambda x: bootstrap(x, log_bound=0), prune=True)
        run(ct)
        (plan,) = run._plans.values()
        if plan.runner is None:
            raise RuntimeError("Bootstrap requires CUDA graph replay")
        return plan.linear, lambda: run(ct)

    def check(result):
        error = float(np.max(np.abs(np.asarray(decode(decrypt(result))) - expected)))
        print(f"  level={result.level}, max_abs_error={error:.3g}", flush=True)
        if result.level != params.bootstrap_output_level or not error <= 1e-4:
            raise RuntimeError("Bootstrap output failed the level or slot error check")
        return result.a.tobytes(), result.b.tobytes()

    return prepare, check


def _dispatch_count(linear, kernel):
    # Quotient projections also use the name ren_kernel_to_ring. The original
    # BConv emits a STORE for each output plane, a projection has only one.
    return sum(call.body.op is Op.PROGRAM and call.body.src[0].arg.name == kernel and len(call.body.src[0].src) > 1 for call in linear.src)


def _compare(name, case, args):
    prepare, check = case
    sync = Device.default.synchronize
    replays = []
    reference = None
    print(name, flush=True)
    for mode, (label, kernel) in enumerate(_VARIANTS):
        sync()
        with Context(BCONV_SCHEDULE=mode):
            start = perf_counter()
            linear, replay = prepare()
            sync()
            setup = perf_counter() - start
        count = _dispatch_count(linear, kernel)
        if count == 0:
            raise RuntimeError(f"Schedule {label} did not dispatch {kernel}")
        print(f"  {label} setup={setup:.3f}s, {kernel} calls={count}/{len(linear.src)}", flush=True)
        with Context(BCONV_SCHEDULE=mode):
            actual = check(replay())
        if mode == 0:
            reference = actual
        elif reference != actual:
            raise RuntimeError(f"Schedule {label} output bytes differ from A")
        replays.append(replay)

    # Balance both order and preceding variant every six rounds.
    samples = [[] for _ in replays]
    orders = tuple(permutations(range(len(replays))))
    sync()
    for i in range(args.warmups + args.samples):
        for m in orders[i % len(orders)]:
            with Context(BCONV_SCHEDULE=m):
                start = perf_counter()
                replays[m]()
                sync()
                elapsed = perf_counter() - start
            if i >= args.warmups:
                samples[m].append(elapsed)
    for mode, replay in enumerate(replays):
        with Context(BCONV_SCHEDULE=mode):
            if check(replay()) != reference:
                raise RuntimeError(f"Schedule {_VARIANTS[mode][0]} output changed during replay")
    scale, unit = (1e6 / _COPIES, "us") if name == "BConv" else (1e3, "ms")
    for (label, _), times in zip(_VARIANTS, samples, strict=True):
        p25, p75 = np.percentile(times, [25, 75]) * scale
        savings = 100 * (1 - median(times) / median(samples[0]))
        print(f"  {label}: median={median(times) * scale:.4f} {unit}, IQR=[{p25:.4f}, {p75:.4f}] {unit}, reduction vs A={savings:+.2f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("micro", "bootstrap"))
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--samples", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0:
        parser.error("samples must be positive and warmups nonnegative")
    device = Device.DEFAULT
    if not Device.is_cuda(device):
        parser.error("A CUDA GPU and NVRTC are required")
    params = cheddar40()
    print(f"{device} {Device[device].arch}, synchronized wall time, {args.warmups} warmups, {args.samples} samples per schedule")
    with Context(GRAPH=1, BCONV_SCHEDULE=0):
        if args.only != "bootstrap":
            # Compare one key-switch digit and the whole Q basis at the same output size.
            for input_limbs in (12, 47):
                print(f"uint32 N=65536, {input_limbs}→59 limbs, {_COPIES} serial calls per graph, amortized time per BConv")
                _compare("BConv", _micro(params, input_limbs), args)
        if args.only != "micro":
            keys = keygen(params, hoist_bootstrap_rotations=True).realize()
            with keys.context() as ctx:
                ctx.precompute_bootstrap(log_bound=0)
                _compare("Bootstrap", _bootstrap(params), args)


if __name__ == "__main__":
    main()
