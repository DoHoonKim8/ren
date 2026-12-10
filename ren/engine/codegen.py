from ren.dtype import DType, dtypes
from ren.engine import rules
from ren.engine.pattern import RuleSet, rewrite
from ren.ir import Node, Op, spec


def lower_kernel(kernel: Node, supported: frozenset[DType], *, lowerings: RuleSet | None = None) -> Node:
    """Validate a scheduled kernel, expand selected operations, then lower its arithmetic for the target."""
    nodes = tuple(kernel.toposort())
    if any(rules.kernel_constants.match(n) is not None for n in nodes):
        kernel = rewrite(kernel, rules.kernel_constants)
        nodes = tuple(kernel.toposort())
    spec.validate_kernel(nodes)
    if lowerings is not None and (expanded := lowerings.match(kernel)) is not None:
        kernel = expanded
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
