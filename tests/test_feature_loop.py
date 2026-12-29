import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("just") is None, reason="requires just")
@pytest.mark.parametrize(
    "reply, cli_exit, expected",
    [
        ("IMPLEMENTED\nVerified", 0, 0),
        ("ALREADY_SUPPORTED", 0, 0),
        ("BLOCKED", 0, 1),
        ("NEEDS_IR_DESIGN", 0, 1),
        ("", 0, 1),
        ("Unverified\nIMPLEMENTED", 0, 1),
        ("IMPLEMENTED", 7, 7),
    ],
)
def test_feature_recipe(tmp_path: Path, reply: str, cli_exit: int, expected: int):
    cli = tmp_path / "codex"
    cli.write_text("""#!/bin/sh
set -eu
cat > "$TMPDIR/prompt"
while [ "$1" != --output-last-message ]; do shift; done
printf '%s' "$REPLY" > "$2"
exit "$CLI_EXIT"
""")
    cli.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}", TMPDIR=str(tmp_path), REPLY=reply, CLI_EXIT=str(cli_exit))
    request = "Lower 'BConv'\nPreserve %s and $(echo literal)"
    result = subprocess.run(
        ["just", "feature", request], cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == expected, result.stderr
    assert (tmp_path / "prompt").read_text().endswith(f"\n\n{request}\n")
    assert not list(tmp_path.glob("ren-feature.*"))
