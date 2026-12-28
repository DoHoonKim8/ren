from ren.dtype import dtypes
from ren.engine.deps import add_dependencies
from ren.ir import Node


def _buf(size: int) -> Node:
    return Node.alloc("python", size, dtypes.uint8)


def _kernel(*args: Node, writes: tuple[int, ...] = (0,)) -> Node:
    body = Node.sink(*(Node.param(i, args[i]).store(Node.const(0, args[i].dtype)) for i in writes))
    return body.call(*args)


def test_dependencies_cover_every_output():
    x, a, b, y = [_buf(8) for _ in range(4)]
    produce = _kernel(a, x, b, writes=(0, 2))
    read = _kernel(y, b)
    update = _kernel(a, a, y)

    ordered = add_dependencies(Node.linear(produce, read, update))
    ready = read.after(produce)
    assert ordered is Node.linear(produce, ready, update.after(produce, ready))


def test_disjoint_views_are_independent():
    arena = _buf(256)
    left = arena.view(64, 0)
    right = arena.view(64, 128)
    src = _buf(64)

    linear = Node.linear(left.store_call(src), _kernel(right, src))
    assert add_dependencies(linear) is linear


def test_read_waits_for_overlapping_write():
    arena = _buf(256)
    written = arena.view(96, 32)
    read = arena.view(96, 64)
    src = _buf(96)

    copy, kernel = written.store_call(src), _kernel(read, src)
    assert add_dependencies(Node.linear(copy, kernel)) is Node.linear(copy, kernel.after(copy))


def test_writes_wait_for_readers_of_each_range():
    arena = _buf(256)
    full = arena.view(128, 0)
    left = arena.view(64, 0)
    right = arena.view(64, 64)
    src = _buf(64)

    read = _kernel(_buf(128), full)
    a, b = left.store_call(src), right.store_call(src)
    assert add_dependencies(Node.linear(read, a, b)) is Node.linear(read, a.after(read), b.after(read))


def test_nested_views_use_byte_offsets():
    arena = _buf(32)
    words = arena.view(4, 8, dtypes.uint32)
    write = arena.view(8, 16).store_call(_buf(8))
    left = _buf(8).store_call(words.view(8, 0, dtypes.uint8))
    right = _buf(8).store_call(words.view(8, 2, dtypes.uint8))
    assert add_dependencies(Node.linear(write, left, right)) is Node.linear(write, left, right.after(write))
