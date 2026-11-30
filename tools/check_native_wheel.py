"""Fail if an installed wheel falls back silently or has wrong ABI/version tags."""

import importlib.metadata
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import hcc_native

from hcc.compression import _native

assert _native.module is hcc_native, "installed native extension is not dispatched"
root = Path(__file__).resolve().parents[1]
expected = tomllib.loads((root / "rust/Cargo.toml").read_text())["package"]["version"]
dist = importlib.metadata.distribution("healpix-compress-native")
assert dist.version == expected, (dist.version, expected)
wheel = dist.read_text("WHEEL")
assert "Tag: cp311-abi3-manylinux" in wheel, wheel
subprocess.run(
    [sys.executable, "-c", "from hcc.compression import _native; assert _native.module is None"],
    env={**os.environ, "HCC_NATIVE": "0"},
    check=True,
)
print(f"Native {dist.version}: abi3 wheel, native dispatch and disabled fallback verified")
