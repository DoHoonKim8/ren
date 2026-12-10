import ctypes
import os
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property
from typing import Any, ClassVar

from ren.backend import Backend
from ren.buffer import Buffer
from ren.context import BCONV_MMA, DEBUG, RESCALE_MMA
from ren.dtype import dtypes
from ren.engine import codegen
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node, from_rns_limb_count
from ren.kernel import KernelSpec
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.random import ChaChaRng
from ren.ring import Residue, RingSpec
from ren.tables import Tables, _get_base_change
from ren.utils import find_contiguous_subset

from . import SUPPORTED_DTYPES, api as cuda
from .allocator import CUDAAllocator
from .compiler import CUDACompiler
from .graph import CUDAQueueGraphRunner
from .kernels import get_headers, load_kernel
from .ntt import _select_ntt_schedule
from .queue import ComputeQueue, CopyQueue, Signal
from .renderer import CUDARenderer


_RESIDUE_MODE = {
    Residue.NONNEGATIVE: "RenResidueMode::Nonnegative",
    Residue.BALANCED: "RenResidueMode::Balanced",
}


def _bconv_kernel(arch: str | None, src: RingSpec, dst: RingSpec) -> str:
    k, d = len(src.moduli), len(dst.moduli)
    if dst.is_quotient_of(src):
        # Shared limbs are only copied, so there is no CRT work to move onto Tensor Cores.
        return "ren_base_change_coeff"
    tiled = src.dtype is dtypes.uint64 and k <= 3
    tiled_u32 = src.dtype is dtypes.uint32 and k <= 47
    if BCONV_MMA.value == -1:
        if arch == "sm_120" and src.n == 65536 and tiled_u32 and 33 <= d <= 59 and (k <= 12 or dst.moduli[12:] == src.moduli):
            return "ren_base_change_mma_u32"
        if arch == "sm_120" and src.n == 65536 and tiled and 15 <= d <= 30:
            # K Shoup products each contribute < 1.5q, the correction < Kq.
            if 5 * k * max(dst.moduli) < 2 * (1 << 64):
                return "ren_base_change_shoup"
            return "ren_base_change_mma_tiled"
    elif BCONV_MMA and arch is not None and int(arch.removeprefix("sm_")) >= 80 and k * src.dtype.itemsize * 255**2 < 2**31:
        if tiled_u32:
            return "ren_base_change_mma_u32"
        return "ren_base_change_mma_tiled" if tiled else "ren_base_change_mma"
    if dst.moduli[:k] == src.moduli:
        return "ren_rns_prefix_extend"
    return "ren_base_change_coeff"


def _shoup_source(src: RingSpec, dst: RingSpec) -> str:
    k, d = len(src.moduli), len(dst.moduli)
    radix = 1 << 64
    crt = _get_base_change(src.moduli, dst.moduli)
    # The source weights decode Montgomery inputs. Destination weights encode
    # the normal-form CRT partials back into the destination Montgomery domain.
    inv = [w * pow(radix, -1, p) % p for p, w in zip(src.moduli, crt.inv_src, strict=True)]
    weights = [[w * radix % q for w in row] for q, row in zip(dst.moduli, crt.mi_mod, strict=True)]
    indices = {p: i for i, p in enumerate(src.moduli)}

    def words(values) -> str:
        return "{" + ", ".join(f"{v}ULL" for v in values) + "}"

    arrays = [
        words(src.moduli),
        words(inv),
        words(w * radix // p for p, w in zip(src.moduli, inv, strict=True)),
        words(dst.moduli),
        "{" + ", ".join(words(row) for row in weights) + "}",
        "{" + ", ".join(words(w * radix // q for w in row) for q, row in zip(dst.moduli, weights, strict=True)) + "}",
        words(-m * radix % q for m, q in zip(crt.prod_src_mod_dst, dst.moduli, strict=True)),
        words(indices.get(q, k) for q in dst.moduli),
    ]
    return load_kernel("base_change_shoup.cu") + f"__device__ constexpr RenShoupBasis<{k}, {d}> basis = {{{', '.join(arrays)}}};"


def _rescale_kernel(arch: str | None, src: RingSpec, dst: RingSpec) -> str:
    if not dst.is_quotient_of(src):
        return "ren_rescale_mixed"
    if src.dtype is dtypes.uint64 and len(src.moduli) - len(dst.moduli) == 3:
        if RESCALE_MMA.value == -1:
            if arch == "sm_120" and src.n == 65536 and 12 <= len(dst.moduli) <= 27:
                return "ren_rescale_mma"
        elif RESCALE_MMA and arch is not None and int(arch.removeprefix("sm_")) >= 80:
            return "ren_rescale_mma"
    return "ren_rescale_quotient"


def _validate_chacha_blocks(blocks: int) -> None:
    if blocks > 1 << 32:
        raise ValueError("Random operation exceeds the ChaCha20 block counter")


@dataclass
class CUDAKernelSpec:
    func: Any
    grid: tuple[int, ...]
    block: tuple[int, ...]
    shared_mem: int
    fixed_args: list[Any]
    buf_indices: tuple[int, ...]

    def args(self, bufs: list[Buffer]) -> list[Any]:
        return [ctypes.c_void_p(int(bufs[i]._buf)) for i in self.buf_indices] + self.fixed_args


@dataclass
class CUDAKernelProgram:
    specs: list[CUDAKernelSpec]
    backend: CUDABackend

    def __call__(self, bufs: list[Buffer]) -> None:
        cuda.ctx_set_current(self.backend.context)
        for spec in self.specs:
            self.backend.compute_queue.launch(spec.func, spec.grid, spec.block, spec.args(bufs), spec.shared_mem)


class CUDABackend(Backend):
    arch: str
    device: str
    graph = CUDAQueueGraphRunner
    _all_backends: ClassVar[list[CUDABackend]] = []

    def __init__(self, device: str):
        device_id = int(device.split(":")[1]) if ":" in device else 0
        self.device = device

        cuda.init(0)

        self.device_id = device_id
        self.cu_device = cuda.device_get(device_id)
        self.arch = cuda.get_arch(device_id)
        self.compiler = CUDACompiler(self.arch, headers=get_headers())
        self.context = cuda.ctx_create(self.cu_device)

        cuda.ctx_set_current(self.context)

        # Enable peer access against already-open CUDA backends so inter-device
        # copies can use direct device pointers when the hardware supports it.
        for other in CUDABackend._all_backends:
            if cuda.device_can_access_peer(self.device_id, other.device_id):
                cuda.ctx_set_current(other.context)
                cuda.ctx_enable_peer_access(self.context)
                cuda.ctx_set_current(self.context)
                cuda.ctx_enable_peer_access(other.context)
                if DEBUG >= 2:
                    print(f"P2P enabled: {device} <-> {other.device}")

        CUDABackend._all_backends.append(self)

        # Keep compute and copy on separate queues and use one signal per queue
        # for cross-queue waits. That preserves overlap without introducing a
        # full graph dependency tracker here.
        self.compute_queue = ComputeQueue()
        self.copy_queue = CopyQueue()
        self._copy_signal = Signal()
        self._compute_signal = Signal()

        self.sm_count = cuda.device_get_sm_count(device_id)
        self._allocator = CUDAAllocator(self)
        self.renderer = CUDARenderer()
        self.tables = Tables(device)
        self._block_size_cache: dict[tuple, int] = {}
        self._make_kernel_cache: dict[tuple[Node, int, int], CUDAKernelProgram] = {}
        # We can't allocate buffers in the constructor, so set default rng lazily
        self._default_rng: ChaChaRng | None = None
        if DEBUG >= 1:
            print(f"cuda backend init device={device} arch={self.arch}")

    @property
    def allocator(self) -> CUDAAllocator:
        return self._allocator

    def set_default_rng(self, rng: ChaChaRng):
        if not isinstance(rng, ChaChaRng):
            raise TypeError("rng must be a ChaChaRng")
        if rng.device != self.device:
            raise ValueError(f"RNG device mismatch: {rng.device} != {self.device}")
        self._default_rng = rng

    def default_rng(self) -> ChaChaRng:
        if self._default_rng is None:
            self.set_default_rng(ChaChaRng(self.device, os.urandom(ChaChaRng.seed_size)))
        assert self._default_rng is not None
        return self._default_rng

    def _launch_dims(self, func: Any, size: int, shared_mem: int = 0) -> tuple[tuple[int], tuple[int]]:
        block_hint = self._get_optimal_block_size(func, shared_mem)
        grid_hint = (size + block_hint - 1) // block_hint
        waves = (grid_hint + self.sm_count - 1) // self.sm_count
        # decrease the block size to try to launch full waves
        denom = 32 * waves * self.sm_count
        warps_per_block = (size + denom - 1) // denom
        block_hint_2 = 32 * warps_per_block
        # stalls tend to increase below 4 warps / sm
        block = max(min(block_hint, 128), block_hint_2)
        grid = (size + block - 1) // block
        return (grid,), (block,)

    def _get_optimal_block_size(self, func: Any, shared_mem_bytes: int = 0) -> int:
        cache_key = (id(func), shared_mem_bytes)
        if cache_key in self._block_size_cache:
            return self._block_size_cache[cache_key]

        _, block = cuda.occupancy_max_potential_block_size(func, shared_mem_bytes)
        self._block_size_cache[cache_key] = block
        if DEBUG >= 2:
            print(f"occupancy: block={block} smem={shared_mem_bytes}")
        return block

    def synchronize(self) -> None:
        cuda.ctx_set_current(self.context)
        self.compute_queue.synchronize()
        self.copy_queue.synchronize()

    def finalize(self) -> None:
        try:
            cuda.ctx_set_current(self.context)
            self.synchronize()
            self.allocator.free_cache()
            self.allocator.free_staging()
            # Close queue-owned handles before releasing the device's primary
            # context reference.
            self._copy_signal.close()
            self._compute_signal.close()
            self.compute_queue.close()
            self.copy_queue.close()
            cuda.primary_ctx_release(self.cu_device)
        except Exception:
            pass
        if self in CUDABackend._all_backends:
            CUDABackend._all_backends.remove(self)

    def _get_input_slot(self, node: Node) -> int:
        slot = node.base
        if slot.op is Op.PARAM:
            return slot.arg.slot
        raise RuntimeError(f"Expected PARAM, got {slot.op}")

    def make_kernel(self, ast: Node) -> CUDAKernelProgram:
        # The body, its order and definition boundaries determine rendering and launch planning.
        key = (ast, BCONV_MMA.value, RESCALE_MMA.value)
        if (program := self._make_kernel_cache.get(key)) is None:
            spec = KernelSpec(codegen.lower_kernel(ast, SUPPORTED_DTYPES))
            build = self._launch_handlers.dispatch(spec.ast)
            assert build is not None, f"Invalid kernel received by cuda device {spec.ast.op}"
            cuda.ctx_set_current(self.context)
            program = self._make_kernel_cache[key] = CUDAKernelProgram(build(spec), self)
        return program

    def _compile_file(self, filename: str, name: str) -> Any:
        return self._compile(load_kernel(filename), name)

    @cache
    def _compile(self, source: str, name: str) -> Any:
        cubin, lowered_name = self.compiler.compile(source, f"&{name}")
        # A module belongs to the context it is loaded into.
        cuda.ctx_set_current(self.context)
        func = cuda.module_get_function(cuda.module_load_data(cubin), lowered_name)

        if DEBUG >= 1:
            print(f"compiled kernel: name={name} lowered={lowered_name.decode()}")
        if DEBUG >= 2:
            print(source)

        return func

    @cached_property
    def _launch_handlers(self):
        return rules(
            [
                (pat().sink(pat().store(pat.node(op))), build)
                for op, build in (
                    ({Op.NTT, Op.INTT}, self._build_ntt_launch),
                    (Op.RESCALE, self._build_rescale_launch),
                    (Op.TO_RING, self._build_to_ring_launch),
                    (Op.RANDOM, self._build_random_launch),
                    (Op.TO_RNS, self._build_to_rns_launch),
                    (Op.FROM_RNS, self._build_from_rns_launch),
                )
            ]
            + [(pat(Op.SINK), self._build_generated_launch)]
        )

    def _build_generated_launch(self, spec: KernelSpec) -> list[CUDAKernelSpec]:
        func = self._compile(self.renderer.render(spec.program), spec.ast.arg.name)
        grid, block = self._launch_dims(func, spec.ring.storage_size)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=[], buf_indices=spec.slots)]

    def _build_ntt_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        """Build the NTT launches in phase order, using the output in place after the first phase."""
        out_slot = spec.output_slots[0]
        in_slot = self._get_input_slot(node.src[0])
        ring = spec.ring
        inverse = node.op is Op.INTT
        schedule = _select_ntt_schedule(self.arch, ring, inverse=inverse)
        rt = self.tables.ring(ring)
        psis = rt.ntt_psis_inv if inverse else rt.ntt_psis
        tables = [ctypes.c_void_p(int(buf._buf)) for buf in (psis, rt.primes, rt.mont_p_inv)]
        if inverse:
            tables.append(ctypes.c_void_p(int(rt.n_inv._buf)))
        logn = ctypes.c_int(ring.n.bit_length() - 1)

        specs: list[CUDAKernelSpec] = []
        for i, phase in enumerate(schedule):
            func = self._compile_file("ntt.cu", phase.kernel_name)
            args = [*tables, logn, ctypes.c_int(phase.logm), ctypes.c_int(phase.outer_count)]
            slots = (in_slot, out_slot) if i == 0 else (out_slot, out_slot)
            grid = (*phase.grid_xy, len(ring.moduli))
            specs.append(CUDAKernelSpec(func=func, grid=grid, block=phase.block, shared_mem=phase.shared_bytes, fixed_args=args, buf_indices=slots))
        return specs

    def _build_random_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        out_slot = spec.output_slots[0]
        dist = node.arg.dist
        stream_id = node.arg.stream_id
        key_slot = self._get_input_slot(node.src[0])
        stream_id = int(stream_id)
        match dist:
            case DiscreteGaussian(n=_, stdev=stdev):
                return self._build_random_discrete_gaussian_launch(spec, out_slot, key_slot, stream_id, stdev)
            case SparseTernary():
                return self._build_random_sparse_ternary_launch(spec, out_slot, key_slot, stream_id, dist)
            case Ternary():
                return self._build_random_ternary_launch(spec, out_slot, key_slot, stream_id)
            case UniformBounded(n=_, bound=bound):
                return self._build_random_uniform_bounded_launch(spec, out_slot, key_slot, stream_id, bound)
            case UniformModQ():
                return self._build_random_uniform_mod_q_launch(spec, out_slot, key_slot, stream_id)
            case _:
                raise NotImplementedError(f"Unsupported distribution: {dist}")

    def _build_random_sparse_ternary_launch(
        self,
        spec: KernelSpec,
        out_slot: int,
        key_slot: int,
        stream_id: int,
        dist: SparseTernary,
    ) -> list[CUDAKernelSpec]:
        ring = spec.ring
        func = self._compile_file("rand.cu", f"ren_random_sparse_ternary<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks((dist.h + 15) // 16)
        num_threads = 256
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
            ctypes.c_ulonglong(dist.h),
        ]
        return [CUDAKernelSpec(func=func, grid=(1,), block=(num_threads,), shared_mem=0, fixed_args=args, buf_indices=(out_slot, key_slot))]

    def _build_random_ternary_launch(self, spec: KernelSpec, out_slot: int, key_slot: int, stream_id: int) -> list[CUDAKernelSpec]:
        ring = spec.ring
        func = self._compile_file("rand.cu", f"ren_random_ternary<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks(ring.n)
        num_threads = ring.n
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
        ]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(out_slot, key_slot))]

    def _build_random_uniform_bounded_launch(
        self, spec: KernelSpec, out_slot: int, key_slot: int, stream_id: int, bound: int
    ) -> list[CUDAKernelSpec]:
        if bound >= 1 << 62:
            raise ValueError("CUDA uniform bound must be less than 2^62")
        ring = spec.ring
        func = self._compile_file("rand.cu", f"ren_random_uniform_bounded<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        _validate_chacha_blocks(ring.n)
        num_threads = ring.n
        args = [
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_ulonglong(stream_id),
            ctypes.c_ulonglong(bound),
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
        ]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(out_slot, key_slot))]

    def _build_random_uniform_mod_q_launch(self, spec: KernelSpec, out_slot: int, key_slot: int, stream_id: int) -> list[CUDAKernelSpec]:
        ring = spec.ring
        func = self._compile_file("rand.cu", f"ren_random_uniform_mod_q<{ring.dtype.name}>")
        rt = self.tables.ring(ring)
        num_primes = len(ring.moduli)
        num_threads = ring.n * num_primes
        _validate_chacha_blocks(num_threads)
        args = [ctypes.c_void_p(int(rt.primes._buf)), ctypes.c_ulonglong(stream_id), ctypes.c_ulonglong(ring.n), ctypes.c_ulonglong(num_primes)]
        grid, block = self._launch_dims(func, num_threads)
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(out_slot, key_slot))]

    def _build_random_discrete_gaussian_launch(
        self, spec: KernelSpec, out_slot: int, key_slot: int, stream_id: int, stdev: Fraction
    ) -> list[CUDAKernelSpec]:
        if self.tables.dists.gaussian_max_coefficient(stdev) >= 1 << 127:
            raise ValueError("Gaussian coefficient exceeds the signed 128-bit CUDA range")
        plan = self.tables.dists.discrete_gaussian(stdev)
        ring = spec.ring
        rt = self.tables.ring(ring)
        num_threads = ring.n
        match plan.sample_combination_table:
            case None:
                func = self._compile_file("rand.cu", f"ren_random_sample<{ring.dtype.name}, {plan.base_sample_dtype.name}>")
                _validate_chacha_blocks(ring.n)
                args = [
                    ctypes.c_void_p(int(rt.primes._buf)),
                    ctypes.c_void_p(int(rt.mont_p_inv._buf)),
                    ctypes.c_void_p(int(rt.mont_r2._buf)),
                    ctypes.c_ulonglong(stream_id),
                    ctypes.c_void_p((int(plan.base_sampler_table._buf))),
                    ctypes.c_ulonglong(ring.n),
                    ctypes.c_ulonglong(len(ring.moduli)),
                ]
                grid, block = self._launch_dims(func, num_threads)
            case Buffer():
                func = self._compile_file("rand.cu", f"ren_random_large_discrete_gaussian<{ring.dtype.name}, {plan.base_sample_dtype.name}>")
                _validate_chacha_blocks(ring.n << (plan.sample_combination_table.size - 1))
                args = [
                    ctypes.c_void_p(int(rt.primes._buf)),
                    ctypes.c_void_p(int(rt.mont_p_inv._buf)),
                    ctypes.c_void_p(int(rt.mont_r2._buf)),
                    ctypes.c_ulonglong(stream_id),
                    ctypes.c_void_p((int(plan.base_sampler_table._buf))),
                    ctypes.c_void_p((int(plan.sample_combination_table._buf))),
                    ctypes.c_ulonglong(ring.n),
                    ctypes.c_ulonglong(len(ring.moduli)),
                    ctypes.c_ulonglong(plan.sample_combination_table.size),
                ]
                # The kernel uses warp shuffle to combine base samples, so it can't use more
                # than 2^5 threads per coefficient.  Each thread generates 2 base samples.
                if plan.sample_combination_table.size < 1 or plan.sample_combination_table.size > 6:
                    raise ValueError("Number of merge steps must be between 1 and 6")
                # Block size 128 is usually a decent choice, haven't actually profiled
                block = (1 << (plan.sample_combination_table.size - 1), 1 << (8 - plan.sample_combination_table.size))
                grid = ((ring.n + block[1] - 1) // block[1],)

        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(out_slot, key_slot))]

    def _build_to_rns_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        out_slot = spec.output_slots[0]
        ring = spec.ring
        func = self._compile_file("rns_ops.cu", f"ren_to_rns_limbs<{ring.dtype.name}, {node.arg.limb_count}U>")
        rt = self.tables.ring(ring)
        in_slot = self._get_input_slot(node.src[0])
        launch_size = ring.n * len(ring.moduli)
        grid, block = self._launch_dims(func, launch_size)
        args = [
            ctypes.c_ulonglong(ring.n),
            ctypes.c_ulonglong(len(ring.moduli)),
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_void_p(int(rt.mont_radix32._buf)),
        ]
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(in_slot, out_slot))]

    def _build_from_rns_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        out_slot = spec.output_slots[0]
        ring = spec.ring
        func = self._compile_file("rns_ops.cu", f"ren_from_rns_limbs<{ring.dtype.name}, {len(ring.moduli)}U, {from_rns_limb_count(ring)}U>")
        rt = self.tables.ring(ring)
        in_slot = self._get_input_slot(node.src[0])
        launch_size = ring.n  # one thread per coefficient
        grid, block = self._launch_dims(func, launch_size)
        args = [
            ctypes.c_ulonglong(ring.n),
            ctypes.c_void_p(int(rt.primes._buf)),
            ctypes.c_void_p(int(rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rt.mont_r2._buf)),
            ctypes.c_void_p(int(rt.mont_radix32._buf)),
            ctypes.c_void_p(int(rt.crt_inverses._buf)),
            ctypes.c_void_p(int(rt.crt_partial_prods._buf)),
            ctypes.c_void_p(int(rt.crt_q._buf)),
            ctypes.c_void_p(int(rt.crt_q_half._buf)),
        ]
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(in_slot, out_slot))]

    def _build_rescale_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        out_slot = spec.output_slots[0]
        src_ring = spec.ring
        dst_ring = node.arg

        n = src_ring.n

        src_rt = self.tables.ring(src_ring)
        dst_rt = self.tables.ring(dst_ring)
        rescale_rt = self.tables.rescale(src_ring, dst_ring)

        name = _rescale_kernel(self.arch, src_ring, dst_ring)
        removed = len(set(src_ring.moduli) - set(dst_ring.moduli))
        filename = "rescale_mma.cu" if name == "ren_rescale_mma" else "rescale.cu"
        func = self._compile_file(filename, f"{name}<{src_ring.dtype.name}, {removed}ULL, {len(dst_ring.moduli)}ULL>")
        args = [
            ctypes.c_ulonglong(n),
            ctypes.c_void_p(int(src_rt.primes._buf)),
            ctypes.c_void_p(int(dst_rt.primes._buf)),
            ctypes.c_void_p(int(src_rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(dst_rt.mont_p_inv._buf)),
            ctypes.c_void_p(int(rescale_rt.removed_src_indices._buf)),
            ctypes.c_void_p(int(rescale_rt.dst_src_indices._buf)),
            ctypes.c_void_p(int(rescale_rt.inv_src._buf)),
        ]
        if name == "ren_rescale_mma":
            weights = (rescale_rt.mma_tile_weights, rescale_rt.inv_prod_mont)
            # Four warps per block, each responsible for 16 coefficients.
            grid, block = ((n + 63) // 64,), (128,)
        else:
            weights = (rescale_rt.mi_r2_scaled, rescale_rt.prod_r2_scaled, rescale_rt.inv_prod_mont)
            grid, block = self._launch_dims(func, n)
        args.extend(ctypes.c_void_p(int(buf._buf)) for buf in weights)
        if name == "ren_rescale_mixed":
            args.extend(ctypes.c_void_p(int(buf._buf)) for buf in (rescale_rt.added_prod_removed_mont, rescale_rt.added_prod_dst_mont))

        in_slot = self._get_input_slot(node.src[0])
        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(in_slot, out_slot))]

    def _build_to_ring_launch(self, spec: KernelSpec, *, node: Node) -> list[CUDAKernelSpec]:
        out_slot = spec.output_slots[0]
        src_ring = spec.ring
        dst_ring = node.arg.ring
        in_slot = self._get_input_slot(node.src[0])

        n_coeffs = src_ring.n
        num_src = len(src_ring.moduli)
        num_dst = len(dst_ring.moduli)

        mode = _RESIDUE_MODE[node.arg.residue]
        kernel = _bconv_kernel(self.arch, src_ring, dst_ring)
        params = f"{src_ring.dtype.name}, {num_src}ULL, {num_dst}ULL, {mode}"
        grid: tuple[int, ...]
        block: tuple[int, ...]
        if kernel == "ren_base_change_shoup":
            func = self._compile(_shoup_source(src_ring, dst_ring), f"{kernel}<{num_src}, {num_dst}, {mode}, basis>")
            block = (128,)
            grid = ((n_coeffs + block[0] - 1) // block[0],)
            args: list[Any] = [ctypes.c_ulonglong(n_coeffs)]
        elif kernel in ("ren_base_change_mma_tiled", "ren_base_change_mma_u32"):
            if kernel == "ren_base_change_mma_u32":
                shared_start = find_contiguous_subset(dst_ring.moduli, src_ring.moduli)
                params += f", {-1 if shared_start is None else shared_start}"
            func = self._compile_file(f"{kernel.removeprefix('ren_')}.cu", f"{kernel}<{params}>")
            bc = self.tables.base_change(src_ring, dst_ring)
            src_rt = self.tables.ring(src_ring)
            dst_rt = self.tables.ring(dst_ring)
            block = (128,) if kernel == "ren_base_change_mma_u32" else (256,)
            coeffs_per_block = block[0] // 32 * 16
            grid = ((n_coeffs + coeffs_per_block - 1) // coeffs_per_block,)
            args = [
                ctypes.c_ulonglong(n_coeffs),
                *(
                    ctypes.c_void_p(int(buf._buf))
                    for buf in (src_rt.primes, dst_rt.primes, src_rt.mont_p_inv, dst_rt.mont_p_inv, bc.inv_src, bc.mma_tile_weights)
                ),
            ]
        elif kernel == "ren_rns_prefix_extend":
            func = self._compile_file("rns_ops.cu", f"{kernel}<{params}>")
            bc = self.tables.base_change(src_ring, dst_ring)
            dst_rt = self.tables.ring(dst_ring)
            # Prefix extension keeps the existing limbs and synthesizes the new
            # ones with Montgomery tables.
            launch_size = n_coeffs * num_dst
            grid, block = self._launch_dims(func, launch_size)
            args = [
                ctypes.c_ulonglong(n_coeffs),
                ctypes.c_void_p(int(dst_rt.primes._buf)),
                ctypes.c_void_p(int(dst_rt.mont_p_inv._buf)),
                ctypes.c_void_p(int(bc.inv_src._buf)),
                ctypes.c_void_p(int(bc.mi_r2_scaled._buf)),
                ctypes.c_void_p(int(bc.prod_r2_scaled._buf)),
            ]
        else:
            func = self._compile_file("base_change_mma.cu" if kernel == "ren_base_change_mma" else "base_change.cu", f"{kernel}<{params}>")
            bc = self.tables.base_change(src_ring, dst_ring)
            dst_rt = self.tables.ring(dst_ring)
            src_rt = self.tables.ring(src_ring)
            # General base change may mix copied limbs and lifted limbs, so the
            # kernel receives both the shared-prime index map and the full CRT
            # tables for the remaining destinations.
            if kernel == "ren_base_change_mma":
                # Four warps per block, each processes 16 coefficients.
                grid, block = ((n_coeffs + 63) // 64,), (128,)
                weights = bc.mma_weights
            else:
                grid, block = self._launch_dims(func, n_coeffs)
                weights = bc.mi_r2_scaled
            args = [
                ctypes.c_ulonglong(n_coeffs),
                ctypes.c_void_p(int(src_rt.primes._buf)),
                ctypes.c_void_p(int(dst_rt.primes._buf)),
                ctypes.c_void_p(int(src_rt.mont_p_inv._buf)),
                ctypes.c_void_p(int(dst_rt.mont_p_inv._buf)),
                ctypes.c_void_p(int(bc.dst_src_indices._buf)),
                ctypes.c_void_p(int(bc.inv_src._buf)),
                ctypes.c_void_p(int(weights._buf)),
                ctypes.c_void_p(int(bc.prod_r2_scaled._buf)),
            ]

        return [CUDAKernelSpec(func=func, grid=grid, block=block, shared_mem=0, fixed_args=args, buf_indices=(in_slot, out_slot))]


__all__ = ["CUDABackend"]
