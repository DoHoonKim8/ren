from dataclasses import dataclass
from functools import cache

from ren.engine.rules.modular import mont_mul
from ren.engine.rules.ntt import forward_butterfly, inverse_butterfly
from ren.ir import AxisType, Node
from ren.ir.node import KernelInfo
from ren.ring import RingSpec


@dataclass(frozen=True, slots=True)
class NTTLaunchConfig:
    """One launch covering one or more radix-2 stages, independent of CUDA handles."""

    kernel_name: str
    grid_xy: tuple[int, int]
    block: tuple[int, int]
    shared_bytes: int
    logm: int
    outer_count: int


@cache
def _build_merge_ntt_schedule(ring: RingSpec, *, inverse: bool) -> tuple[NTTLaunchConfig, ...]:
    """Build the complete merge-kernel schedule in execution order."""
    n_power = ring.n.bit_length() - 1
    if 1 <= n_power <= 10:
        tile = 1 << (n_power - 1)
        geometry = [((1, 1), (1, tile), 0, n_power)]
    elif 11 <= n_power <= 17:
        if n_power <= 12:
            first_log_num_threads = 7
            second_log_num_threads = 7
        elif n_power <= 16:
            first_log_num_threads = 8
            second_log_num_threads = 8
        else:
            first_log_num_threads = 8
            second_log_num_threads = 9
        first_outer = n_power - (second_log_num_threads + 1)
        geometry = [
            (
                (1 << (n_power - (first_log_num_threads + 1)), 1),
                (1 << (first_log_num_threads - (first_outer - 1)), 1 << (first_outer - 1)),
                0,
                first_outer,
            ),
            ((1, 1 << first_outer), (1, 1 << second_log_num_threads), first_outer, second_log_num_threads + 1),
        ]
    else:
        raise NotImplementedError(f"merge NTT schedule not implemented for n_power={n_power}")

    direction = "inverse" if inverse else "forward"
    name = f"ren_ntt_{direction}_merge<{ring.dtype.name}>"
    phases = reversed(geometry) if inverse else geometry
    return tuple(
        NTTLaunchConfig(name, grid, block, 2 * block[0] * block[1] * ring.dtype.itemsize, logm, count) for grid, block, logm, count in phases
    )


@cache
def _build_radix8_ntt_schedule(ring: RingSpec, *, inverse: bool) -> tuple[NTTLaunchConfig, ...]:
    """Build launches for the radix-8 kernels' supported 128-by-512 layout."""
    if ring.n != 65536:
        raise NotImplementedError(f"radix-8 NTT schedule not implemented for n={ring.n}")
    rows, columns, values_per_thread = 128, 512, 8
    tile_columns = 64 // ring.dtype.itemsize  # Match the kernels' 64-byte row tiles.
    log_rows = rows.bit_length() - 1
    geometry = [
        ((columns // tile_columns, 1), (rows * tile_columns // values_per_thread, 1), 0, log_rows),
        ((1, rows), (columns // values_per_thread, 1), log_rows, columns.bit_length() - 1),
    ]
    direction = "inverse" if inverse else "forward"
    phases = reversed(geometry) if inverse else geometry

    return tuple(
        NTTLaunchConfig(f"ren_ntt_{direction}_radix8_phase{i}", grid, block, values_per_thread * block[0] * ring.dtype.itemsize, logm, count)
        for i, (grid, block, logm, count) in enumerate(phases)
    )


def _radix8_groups(phase: NTTLaunchConfig, lane: Node, row: Node | int) -> list[tuple[Node, int, Node, int]]:
    """Partition the scheduled stages into groups of up to three radix-2 stages per exchange."""
    groups = []
    for offset in range(0, phase.outer_count, 3):
        count = min(3, phase.outer_count - offset)
        # Each lane owns eight equally spaced values. A short final group packs
        # several independent butterflies, each with its own starting twiddle.
        step = 1 << (phase.outer_count - offset - count)
        group = lane // step
        start = group * (8 * step) + lane % step
        first = group * (8 >> count) + (((1 << phase.logm) + row) << offset)
        groups.append((start, step, first, count))
    return groups


def _radix8_phase(ring: RingSpec, phase: NTTLaunchConfig, src: Node, out: Node, tables: tuple[Node, ...], *, inverse: bool, lazy: bool) -> Node:
    """Build one 128-row or 512-column transform. The second launch updates out in place."""
    scale = inverse and phase.logm == 0
    inputs = (out,) if src is out else (src, out)
    params = tuple(Node.param(i, arg) for i, arg in enumerate(inputs))
    src, dst = params[0], params[-1]
    tables = tables if scale else tables[:3]
    roots, primes, pinvs, *scales = (Node.param(i, arg) for i, arg in enumerate(tables, len(inputs)))
    inputs += tables
    z = Node.range(len(ring.moduli), 2, AxisType.GLOBAL)
    t = Node.range(phase.block[0], 0, AxisType.LOCAL)
    p, pinv = primes.index(z).load(), pinvs.index(z).load()
    origin = z * ring.n
    # The phase transforms 2**outer_count values in each of 2**logm regions.
    span = ring.n >> phase.logm
    stride = span >> phase.outer_count
    columns = stride // phase.grid_xy[0]
    dim = 0 if phase.logm == 0 else 1
    block = Node.range(phase.grid_xy[dim], dim, AxisType.GLOBAL)
    c = t % columns
    base = origin + block * (columns if dim == 0 else span) + c
    groups = _radix8_groups(phase, t // columns, block if dim else 0)
    first_launch = stride == 1 if inverse else phase.logm == 0
    if inverse:
        groups.reverse()
    butterfly = inverse_butterfly if inverse else forward_butterfly
    tile = ready = Node.shared(0, phase.shared_bytes // ring.dtype.itemsize, ring.dtype, out.device)
    for group, (start, step, first, count) in enumerate(groups):
        indices = [start + step * j for j in range(8)]
        slots = [ready.index(i * columns + c) for i in indices]
        if group:
            local = [slot.load() for slot in slots]
        else:
            local = [src.index(base + i * stride).load() for i in indices]
            if first_launch:
                # External buffers may contain any word. Later launches read canonical residues.
                local = [(v < p).where(v, v % p) for v in local]
        for s in reversed(range(count)) if inverse else range(count):
            d = 1 << (count - 1 - s)
            for g in range(4 // d):
                w = roots.index(origin + (first << s) + g).load()
                for j in range(d):
                    a = 2 * d * g + j
                    local[a], local[a + d] = butterfly(local[a], local[a + d], w, p, pinv, lazy=lazy)
        if group + 1 < len(groups):
            # Reuse only the eight slots this lane just read. The barrier transfers ownership.
            ready = tile.after(Node.barrier(*(slot.store(v) for slot, v in zip(slots, local, strict=True))))

    if scale:
        local = [mont_mul(v, scales[0].index(z).load(), p, pinv) for v in local]
    elif lazy:
        if not inverse:
            local = [(v < p + p).where(v, v - (p + p)) for v in local]
        local = [(v < p).where(v, v - p) for v in local]
    stores = Node.sink(*(dst.index(base + i * stride).store(v) for i, v in zip(indices, local, strict=True)))
    body = Node.sink(stores.end(t).end(block).end(z)).replace(arg=KernelInfo(out.device, name=phase.kernel_name))
    return body.call(*inputs)
