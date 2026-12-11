from functools import cache

from ren.dtype import DType, dtypes
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.ir import Node, Op, spec


@cache
def lower_kernel(kernel: Node, supported: frozenset[DType]) -> Node:
    """Validate a scheduled kernel and lower its arithmetic for the target."""
    nodes = tuple(kernel.toposort())
    if any(rules.kernel_constants.match(n) is not None for n in nodes):
        kernel = rewrite(kernel, rules.kernel_constants)
        nodes = tuple(kernel.toposort())
    spec.validate_kernel(nodes)
    normalized = kernel
    if any(n.op is Op.MOD_REDUCE for n in nodes):
        kernel = rules.lower_modular(nodes)
        nodes = tuple(kernel.toposort())
    if dtypes.uint128 not in supported and any(n.dtype is dtypes.uint128 for n in nodes):
        kernel = rewrite(kernel, rules.lower_dtypes() + rules.fold)
        nodes = tuple(kernel.toposort())
    if kernel is not normalized:
        spec.validate(nodes, spec.scalar)
    if not {n.dtype for n in nodes} <= supported | {dtypes.weakint, dtypes.void}:
        raise ValueError("Unsupported kernel dtype")
    return kernel
