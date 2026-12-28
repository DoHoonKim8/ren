import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from ren.context import Context
from tests.utils import cuda_function


@pytest.mark.requires_cuda
@pytest.mark.parametrize("dst", ["cuda:0", pytest.param("cuda:1", marks=pytest.mark.requires_multi_gpu)])
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
def test_module_scope_cuda_jit_exits_cleanly(dst, graph):
    script = textwrap.dedent(
        f"""
        import faulthandler

        faulthandler.enable()
        faulthandler.dump_traceback_later(60, exit=True)

        from ren.poly import Poly
        from tests.utils import mixed_prime_ring
        import ren


        @ren.jit
        def add_one(a: Poly) -> Poly:
            return a.to({dst!r}) + 1


        def main() -> None:
            ring = mixed_prime_ring(1 << 16)
            a = Poly([0] * ring.n, ring, device="cuda:0").realize()
            b = add_one(a)
            print("realized", type(b.realize()).__name__)


        if __name__ == "__main__":
            main()
            print("after main")
        """
    )
    env = os.environ.copy()
    env.setdefault("DEV", "cuda")
    env["GRAPH"] = str(graph)
    env["PYTHONFAULTHANDLER"] = "1"

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=75,
        check=False,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "after main" in result.stdout


@pytest.mark.requires_cuda
def test_compile_without_device_and_run_without_nvrtc(cuda_device):
    # A fresh process ensures earlier tests haven't already opened the device.
    script = textwrap.dedent(
        """
        from unittest.mock import patch
        from ren.backends.cuda import api as cuda
        from ren.poly import Poly
        from tests.utils import _ring

        ring = _ring(16, [31, 31])
        values = list(range(ring.n))
        with patch.object(cuda, "init", side_effect=AssertionError("compilation opened the device")):
            y = Poly(values, ring).ntt().rotate(1)
            body, bindings = y.export()
            linear = Poly.compile(body)

        with patch.object(cuda, "_nvrtc", None):
            Poly.run(linear, bindings)
        assert y.intt().tolist() == Poly(values, ring, device="python").rotate(1).tolist()
        """
    )
    env = os.environ | {"DEV": f"cuda:{cuda_device.arch}"}
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=60)


@pytest.mark.requires_cuda
def test_boolean_debug_enables_cuda_checks(cuda_device):
    source = "#if DEBUG != 1\n#error expected DEBUG=1\n#endif\n__attribute__((global)) void check_debug() {}"
    with Context(DEBUG=True):
        cuda_function(cuda_device, source, "check_debug")


@pytest.mark.requires_cuda
def test_compile_caches_each_entry_point(cuda_device):
    source = "__attribute__((global)) void first() {}\n__attribute__((global)) void second() {}"
    first = cuda_function(cuda_device, source, "first")
    assert cuda_function(cuda_device, source, "second") != first
    assert cuda_function(cuda_device, source, "first") is first
