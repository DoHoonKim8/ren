"""Scalar radix-2 butterflies on canonical Montgomery residues."""

from ren.engine.rules.modular import mod_add, mod_sub, mont_mul
from ren.ir import Node


def forward_butterfly(a: Node, b: Node, w: Node, p: Node, pinv: Node) -> tuple[Node, Node]:
    t = mont_mul(b, w, p, pinv)
    return mod_add(a, t, p), mod_sub(a, t, p)


def inverse_butterfly(a: Node, b: Node, w: Node, p: Node, pinv: Node) -> tuple[Node, Node]:
    return mod_add(a, b, p), mont_mul(mod_sub(a, b, p), w, p, pinv)
