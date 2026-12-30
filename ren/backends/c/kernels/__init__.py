"""C kernel sources (.c) and headers (.h)."""

from functools import cache
from importlib.resources import files


@cache
def load_kernel(filename: str) -> str:
    """Load a kernel source file by name, such as "rescale.c"."""
    return files(__package__).joinpath(filename).read_text(encoding="utf-8")


__all__ = ["load_kernel"]
