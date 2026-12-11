from collections.abc import Iterable
from dataclasses import dataclass

from ren.ir import Node, Op
from ren.ring import RingSpec, Domain


@dataclass(frozen=True, slots=True)
class KernelInfo:
    """Kernel metadata attached to compute SINK roots."""

    device: str
    ring: RingSpec | None = None  # Ring for inputs
    domain: Domain | None = None  # Domain for CONST expansion (NTT=broadcast, COEFF=sparse)
    name: str = "ren_kernel"


def kernel_params(nodes: Iterable[Node]) -> tuple[Node, ...]:
    """Return parameters in CALL slot order, preserving gaps in the slot numbers."""
    return tuple(sorted((node for node in nodes if node.op is Op.PARAM), key=lambda node: node.arg.slot))


def get_output_slots(body: Node) -> tuple[int, ...]:
    """Output buffer positions for a lowered kernel or copy."""
    if body.op is Op.COPY:
        return (0,)
    assert body.op is Op.SINK and body.src, "compute body must contain STOREs"
    targets = tuple(store.src[0].src[0] if store.src[0].op is Op.INDEX else store.src[0] for store in body.src)
    assert all(store.op is Op.STORE for store in body.src) and all(target.op is Op.PARAM for target in targets)
    return tuple(target.arg.slot for target in targets)


__all__ = [
    "KernelInfo",
    "kernel_params",
    "get_output_slots",
]
