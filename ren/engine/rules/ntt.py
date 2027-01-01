"""Scalar radix-2 butterflies with a canonical Montgomery twiddle w < p.

For a word of radix R, p < R/2 and ordinary butterflies map [0, p) to [0, p).
Lazy butterflies require 4p < R. The forward range is [0, 4p) and the inverse
range is [0, 2p), for both inputs and outputs. Each product with w is below
R*p, so its lazy Montgomery reduction is below 2p.
"""

from ren.engine.rules.modular import mod_add, mod_sub, mont_mul
from ren.ir import Node


def forward_butterfly(a: Node, b: Node, w: Node, p: Node, pinv: Node, *, lazy: bool = False) -> tuple[Node, Node]:
    t = mont_mul(b, w, p, pinv, lazy=lazy)
    if lazy:
        # Keep both outputs below 4p by bringing the left operand below 2p.
        a = (a < p + p).where(a, a - (p + p))
        return a + t, a + (p + p) - t
    return mod_add(a, t, p), mod_sub(a, t, p)


def inverse_butterfly(a: Node, b: Node, w: Node, p: Node, pinv: Node, *, lazy: bool = False) -> tuple[Node, Node]:
    if lazy:
        # The sum and Montgomery product both stay below 2p.
        return mod_add(a, b, p + p), mont_mul(a + (p + p) - b, w, p, pinv, lazy=True)
    return mod_add(a, b, p), mont_mul(mod_sub(a, b, p), w, p, pinv)
