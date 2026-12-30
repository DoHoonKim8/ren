from functools import cache
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile

from ren.context import CACHE_DIR, CCACHE, getenv

_CC_ARGS = (*shlex.split(getenv("CC", "cc")), "-shared", "-fPIC", "-O2", "-DREN_KERNEL=", "-x", "c", "-")


def library_path(src: str) -> Path | None:
    if not CCACHE:
        return None
    key = "\0".join([sys.platform, platform.machine(), *_CC_ARGS, src])
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return Path(CACHE_DIR.value).absolute() / f"c_{digest}.so"


class CCompiler:
    """
    Compiles C source to a shared library with the system C compiler.

    Compiled libraries are cached to disk by default. Disable with CCACHE=0.
    """

    def is_available(self) -> bool:
        return shutil.which(_CC_ARGS[0]) is not None

    def _compile(self, src: str, directory: str) -> Path:
        out = Path(directory) / "kernel.so"
        result = subprocess.run([*_CC_ARGS, "-o", str(out)], input=src.encode(), capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"C compilation failed:\n{result.stderr.decode()}")
        return out

    def compile(self, src: str, name: str) -> bytes:
        """Compile all entry points in the source into one shared library."""
        return self._compile_library(src)

    @cache
    def _compile_library(self, src: str) -> bytes:
        if (path := library_path(src)) is None:
            with tempfile.TemporaryDirectory() as tmp:
                return self._compile(src, tmp).read_bytes()

        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                os.replace(self._compile(src, tmp), path)
        return path.read_bytes()
