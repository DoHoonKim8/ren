import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

from ren.context import CACHE_DIR, CC, CCACHE


class CCompiler:
    """
    Compiles C source to a shared library with the system C compiler.

    Compiled libraries are cached to disk by default. Disable with CCACHE=0.
    """

    def __init__(self) -> None:
        self.args = [*shlex.split(CC.value), "-shared", "-fPIC", "-O2", "-x", "c", "-"]

    def _cache_path(self, src: str) -> Path:
        key = "\0".join([sys.platform, platform.machine(), *self.args, src])
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return Path(CACHE_DIR.value).absolute() / f"c_{digest}.so"

    def _compile(self, src: str, directory: str) -> Path:
        out = Path(directory) / "kernel.so"
        result = subprocess.run([*self.args, "-o", str(out)], input=src.encode(), capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"C compilation failed:\n{result.stderr.decode()}")
        return out

    def compile(self, src: str) -> ctypes.CDLL:
        """Compile C source and load the resulting shared library."""
        if not CCACHE:
            with tempfile.TemporaryDirectory() as tmp:
                return ctypes.CDLL(self._compile(src, tmp))

        path = self._cache_path(src)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                os.replace(self._compile(src, tmp), path)
        return ctypes.CDLL(path)
