"""Check CUDA program lowering without a GPU."""

from ren.backends.cuda.renderer import CUDARenderer
from ren.dtype import dtypes
from ren.engine.codegen import to_program
from ren.engine.schedule import schedule
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ParamArg
from ren.poly import Poly
from ren.ring import Domain
from tests.utils import _ring, render_cuda


def test_generated_program():
    ring = _ring(16, [31, 31])
    out, a, b = (Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "cuda:0")) for i in range(3))
    idx = Node(Op.GIDX, dtypes.index)
    value = (a.index(idx).load() + b.index(idx).load()).mod_reduce(None)
    body = Node.sink(out.index(idx).store(value)).replace(arg=KernelInfo("cuda:0", ring, Domain.NTT, name="add"))

    program = to_program(body, CUDARenderer())
    sink, source = program.src
    assert (program.op, sink.op, source.op) == (Op.PROGRAM, Op.SINK, Op.SOURCE)
    assert program.arg.params == (out, a, b) and program.arg.outs == (0,)
    assert program.arg.threads == ring.storage_size
    assert f"void {sink.arg.name}(" in source.arg


def test_ntt_rotation_and_multiplication_share_cuda_source():
    ring = _ring(4, [31])
    x, y = (Poly(values, ring).ntt().realize() for values in ([1, 2, 3, 4], [4, 3, 2, 1]))
    linear, _ = schedule(Node.sink(x.rotate(1).node, (x * y).node))
    rotate, mul = linear.src
    assert render_cuda(rotate.body) == render_cuda(mul.body)
