"""Time three synchronized replays of a full CKKS bootstrap on CUDA.

Run each mode in a fresh process on the same GPU. With BCONV_MMA unset,
Ren selects the tuned Shoup kernel for the measured SM120 bootstrap shapes.
To compare tensor-core rescale against scalar rescale, keep BCONV_MMA fixed:
  DEV=cuda RESCALE_MMA=0 uv run python benchmarks/bootstrap_bconv.py
  DEV=cuda RESCALE_MMA=1 uv run python benchmarks/bootstrap_bconv.py
To compare BConv modes:
  DEV=cuda uv run python benchmarks/bootstrap_bconv.py
  DEV=cuda BCONV_MMA=0 uv run python benchmarks/bootstrap_bconv.py
  DEV=cuda BCONV_MMA=1 uv run python benchmarks/bootstrap_bconv.py
Pass --cheddar-params /path/to/parameters/bootparam_40.json to use Cheddar's
uint32 level schedule with Ren's hoisted bootstrap.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import ren
from cuda.bindings import driver
from ren.bigfloat import BigFloat
from ren.context import BCONV_MMA, RESCALE_MMA
from ren.ckks import BootstrappingParams, CKKSLevel, CKKSParams, Ciphertext, bootstrap, decode, decrypt, encode, encrypt, keygen
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Op
from ren.random import set_global_rng_seed


def _cheddar_params(path: Path) -> CKKSParams:
    config = json.loads(path.read_text())
    terminal = tuple(reversed(config["terminal_primes"]))
    main = tuple(config["main_primes"])
    bases = [terminal[len(terminal) - t :] + main[:m] for m, t in config["level_config"]]
    scale = BigFloat(2) ** config["log_default_scale"]
    levels = [CKKSLevel(moduli=bases[0], scale=scale)]
    for old, new in zip(bases[:-1], bases[1:], strict=True):
        scale = (scale * prod(q for q in new if q not in old) / prod(q for q in old if q not in new)).sqrt()
        levels.append(CKKSLevel(moduli=new, scale=scale))
    return CKKSParams.from_levels(
        n=1 << config["log_degree"],
        dtype=dtypes.uint32,
        levels=tuple(levels),
        ks_primes=tuple(config["auxiliary_primes"]),
        ks_digit_sizes=(12, 12, 12, 11),
        log_range=0,
        boot_params=BootstrappingParams(
            cts_depth=config["num_cts_levels"],
            stc_depth=config["num_stc_levels"],
            exp_degree=30,
            squaring_count=3,
            failure_probability=2**-64,
            sparse_encapsulation_weight=config["sparse_hamming_weight"],
        ),
        bootstrap_base_level=CKKSLevel(moduli=bases[0], scale=BigFloat(prod(bases[0])) / 32),
        security=128,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cheddar-params", type=Path, help="path to Cheddar's 32-bit bootparam_40.json")
    cheddar_path = parser.parse_args().cheddar_params
    cheddar = cheddar_path is not None
    if not Device.is_cuda(Device.DEFAULT):
        raise RuntimeError("Set DEV=cuda to benchmark CUDA")
    params = _cheddar_params(cheddar_path) if cheddar else CKKSParams.default()
    seed, amplitude = (940, 0.5) if cheddar else (42, 0.25)
    values = np.random.default_rng(seed).uniform(-amplitude, amplitude, params.slot_count).tolist()
    set_global_rng_seed(seed)
    backend = Device[Device.DEFAULT]
    mma = BCONV_MMA.value
    rescale_mma = RESCALE_MMA.value
    print(f"device={backend.arch} n={params.n} dtype={params.dtype} slots={params.slot_count} BCONV_MMA={mma} RESCALE_MMA={rescale_mma}", flush=True)
    keys = keygen(params, hoist_bootstrap_rotations=cheddar).realize()
    ctx = keys.context(default_level=16 if cheddar else None)
    if cheddar:
        ctx.precompute_bootstrap(log_bound=0)
    with ctx:
        ct = encrypt(encode(values, level=0, msg_bound=1)).realize()

        @ren.jit(prune=True)
        def run(ct: Ciphertext) -> Ciphertext:
            return bootstrap(ct, log_bound=0)

        print("Capturing bootstrap", flush=True)
        for _ in range(3 if cheddar else 2):
            run(ct)
            backend.synchronize()
        names: Counter[str] = Counter()
        for plan in run._plans.values():
            if plan.runner is None:
                raise RuntimeError("Expected a CUDA graph replay")
            for call in plan.linear.src:
                if call.src[0].op is Op.COPY:
                    continue
                for spec in backend.make_kernel(call.src[0]).specs:
                    status, name = driver.cuFuncGetName(spec.func)
                    if status != driver.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(status)
                    for kernel in (
                        "ren_rescale_mma",
                        "ren_rescale_quotient",
                        "ren_rescale_mixed",
                        "ren_base_change_shoup",
                        "ren_base_change_mma_tiled",
                        "ren_base_change_mma_u32",
                        "ren_base_change_mma",
                        "ren_base_change_coeff",
                        "ren_rns_prefix_extend",
                    ):
                        if kernel.encode() in name:
                            names[kernel] += 1
                            break
        rescale = {kernel: count for kernel, count in names.items() if kernel.startswith("ren_rescale")}
        bconv = {kernel: count for kernel, count in names.items() if kernel not in rescale}
        print("BConv launches per replay:", bconv, flush=True)
        print("Rescale launches per replay:", rescale, flush=True)
        tensor_calls = sum(count for kernel, count in names.items() if kernel.startswith("ren_base_change_mma"))
        if not bconv or (mma == 0 and (tensor_calls or names["ren_base_change_shoup"])) or (mma == 1 and tensor_calls != sum(bconv.values())):
            raise RuntimeError("CUDA graph does not use the requested BConv implementation")
        if not rescale or (rescale_mma == 0 and names["ren_rescale_mma"]) or (rescale_mma == 1 and not cheddar and not names["ren_rescale_mma"]):
            raise RuntimeError("CUDA graph does not use the requested rescale implementation")
        trials_ms = []
        for trial in range(1, 4):
            backend.synchronize()
            start = perf_counter()
            result = run(ct)
            backend.synchronize()
            elapsed_ms = 1000 * (perf_counter() - start)
            trials_ms.append(elapsed_ms)
            decoded = decode(decrypt(result))
            max_err = max(abs(actual - expected) for actual, expected in zip(decoded, values, strict=True))
            print(f"trial={trial} bootstrap_ms={elapsed_ms:.3f} max_slot_error={max_err:.3g}", flush=True)
            if result.level != params.bootstrap_output_level or not np.isfinite(max_err) or max_err > (0.02 if cheddar else 1e-5):
                raise RuntimeError("Bootstrap verification failed")
            if trial == 3:
                digest = sha256()
                for poly in result.polys():
                    digest.update(poly.tobytes())
                print(f"ciphertext_sha256={digest.hexdigest()}", flush=True)
            del result
        print(f"mean_ms={mean(trials_ms):.3f} median_ms={median(trials_ms):.3f}", flush=True)


if __name__ == "__main__":
    main()
