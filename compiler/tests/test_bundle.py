# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bundle import package

ROOT = Path(os.getenv("CSCS_ROOT", Path(__file__).resolve().parents[2]))
EX = ROOT / "experiments"


@unittest.skipUnless((EX / "glm53-uniform-scale/registered/.local/tma-scale-opt-linux-arm64").exists(),
                     "Requires the pinned ARM64 executable")
class Bundle(unittest.TestCase):
    def test_package_and_worker_failure(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "stage"
            package(out, EX)
            with self.assertRaises(ValueError):
                package(out, EX)
            self.assertTrue(os.access(out / "cscs_kernels/tma-scale-opt", os.X_OK))
            manifest = out / "SHA256SUMS"
            self.assertEqual(len(manifest.read_text().splitlines()), 9)
            for row in manifest.read_text().splitlines():
                expected, name = row.split()
                self.assertEqual(sha256((out / name).read_bytes()).hexdigest(), expected)
            subprocess.run([sys.executable, "-B", "check.py", "--help"], cwd=out, check=True,
                           capture_output=True, timeout=10)
            results = Path(folder) / "results"
            results.mkdir()
            # In a private temporary bundle substitute a failing first process.
            program = out / "check.py"
            original = sha256(program.read_bytes()).hexdigest()
            program.write_text("""import os, sys
from pathlib import Path
cache = os.environ['TRITON_CACHE_DIR']
assert Path(cache).is_dir()
Path(sys.argv[1]).write_text(cache)
sys.exit(int(sys.argv[1] == 'manual'))
""")
            (results / "SHA256SUMS").write_text(manifest.read_text().replace(
                original, sha256(program.read_bytes()).hexdigest()))
            p = subprocess.run(["bash", "check.sbatch", "--worker", results], cwd=out,
                               capture_output=True, text=True, timeout=15)
            self.assertEqual(p.returncode, 1, p.stderr)
            for case in ("manual", "compiler", "warp", "direct"):
                self.assertFalse(Path((results / case).read_text()).exists())
