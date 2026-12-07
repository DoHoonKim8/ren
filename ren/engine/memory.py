from collections import defaultdict

from ren.dtype import dtypes
from ren.buffer import Buffer, BufferSpec
from ren.ir import Op
from ren.ir.node import Node
from ren.engine.tlsf import TLSFAllocator, round_up
from ren.context import DEBUG


def bind_alloc(alloc: Node) -> Node:
    """Give this allocation its own buffer."""
    return Node.new_buffer(alloc.device, alloc.size, alloc.dtype)


# Ren's memory planner adapts code from tinygrad.
def plan_memory(linear: Node) -> dict[Node, Node]:
    """Return a buffer for each ALLOC in the schedule.

    CALL lifetimes determine which temporaries can share an arena. Allocations
    used by COPY get individual buffers. Existing buffers and PARAMs keep their bindings.
    """
    assert linear.op is Op.LINEAR
    first_use: dict[Node, int] = {}
    last_use: dict[Node, int] = {}
    copied: set[Node] = set()

    for ki, call in enumerate(linear.src):
        allocs = [base for source in call.inputs if (base := source.storage_base).op is Op.ALLOC]
        if call.src[0].op is Op.COPY:
            copied.update(allocs)
        for alloc in allocs:
            if alloc not in first_use:
                first_use[alloc] = ki
            last_use[alloc] = ki

    if not first_use:
        return {}

    by_device: dict[str, list[Node]] = defaultdict(list)
    bound = {alloc: bind_alloc(alloc) for alloc in copied}
    for alloc in first_use:
        if alloc not in copied:
            by_device[alloc.device].append(alloc)

    for device, allocs in by_device.items():
        min_block = 0x1000 if device != "python" else 1
        nbytes = {alloc: alloc.size * alloc.dtype.itemsize for alloc in allocs}

        # Calculate TLSF virtual space (2x for fragmentation headroom)
        required_bytes = sum(round_up(nbytes[alloc], min_block) for alloc in allocs)
        virtual_bytes = round_up(required_bytes * 2, min_block)

        # Create fresh allocator over virtual space (no device allocation yet)
        allocator = TLSFAllocator(virtual_bytes, base=0, block_size=min_block, lv2_cnt=32)

        # Create timeline events sorted by (time, is_alloc) so frees precede allocs at the same step
        events: list[tuple[int, bool, Node]] = []
        for alloc in allocs:
            start = first_use[alloc]
            end = last_use[alloc] + 1
            events.append((start, True, alloc))
            events.append((end, False, alloc))
        events.sort(key=lambda e: (e[0], e[1]))

        # Simulate allocation to find peak concurrent usage
        peak = 0
        offsets: dict[Node, int] = {}
        for _, is_alloc, alloc in events:
            if is_alloc:
                req = round_up(nbytes[alloc], min_block)
                off = allocator.alloc(req)
                offsets[alloc] = off
                peak = max(peak, off + req)
            else:
                allocator.free(offsets[alloc])

        # Allocate arena at peak usage (not full virtual space)
        arena_size = round_up(peak, min_block) if peak > 0 else min_block
        arena = Buffer(BufferSpec(dtype=dtypes.uint8, size=arena_size, device=device))

        if DEBUG >= 2:
            print(f"memory arena device={device} bytes={arena_size}")

        # Arena offsets are in bytes, even for buffers with wider element types.
        for alloc in allocs:
            spec = BufferSpec(dtype=alloc.dtype, size=alloc.size, device=device)
            bound[alloc] = Node.from_buffer(Buffer(spec, base=arena, offset=offsets[alloc]))

    if DEBUG >= 2:
        packed = sum(len(allocs) for allocs in by_device.values())
        print(f"memory plan: packed {packed} buffers into {len(by_device)} arenas")
    return bound
