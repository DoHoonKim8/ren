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


class CCompiler:
    """
    Compiles C source to a shared library with the system C compiler.

    Compiled libraries are cached to disk by default. Disable with CCACHE=0.
    """

    def __init__(self) -> None:
        self.args = [*shlex.split(getenv("CC", "cc")), "-shared", "-fPIC", "-O2", "-DREN_KERNEL=", "-x", "c", "-"]

    def is_available(self) -> bool:
        return shutil.which(self.args[0]) is not None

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

    def compile(self, src: str, name: str) -> bytes:
        """Compile all entry points in the source into one shared library."""
        return self._compile_library(src)

    @cache
    def _compile_library(self, src: str) -> bytes:
        if not CCACHE:
            with tempfile.TemporaryDirectory() as tmp:
                return self._compile(src, tmp).read_bytes()

        path = self._cache_path(src)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                os.replace(self._compile(src, tmp), path)
        return path.read_bytes()
