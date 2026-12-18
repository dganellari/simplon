# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Compare the typed rewrite with the GPU IR measured by the branch reuse probe."""
import os
from pathlib import Path
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
OPT = os.environ.get("SCALE_OPT", str(HERE / ".local/uniform-scale-opt"))
PROBE = Path(os.getenv("SIMPLON_PROBE", HERE / ".local/probe"))
REFERENCE = Path(os.getenv("SIMPLON_REFERENCE", HERE / ".local/reference"))
FLAG = "--ttg-share-branch-buffers"


def optimize(text, *flags):
    proc = subprocess.run([OPT, *flags], input=text, capture_output=True, text=True)
    if proc.returncode:
        raise AssertionError(proc.stderr[:2400])
    return proc.stdout


@unittest.skipUnless((PROBE / "separate.ttgir").exists() and REFERENCE.is_dir(),
                     "Set SIMPLON_PROBE and SIMPLON_REFERENCE to recorded GPU IR directories")
class ShareBuffers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = (PROBE / "separate.ttgir").read_text()
        cls.measured = (PROBE / "shared.ttgir").read_text()

    def test_probe(self):
        self.assertEqual(self.original, (REFERENCE / "guarded.ttgir").read_text())
        self.assertEqual(self.original.count("ttg.local_alloc "), 4)
        result = optimize(self.original, FLAG)
        self.assertEqual(result.count("ttg.local_alloc "), 2)
        self.assertEqual(result.count("ttg.local_dealloc "), 2)
        self.assertEqual(result.count("scf.for "), 2)
        self.assertEqual(result, optimize(self.measured))
        self.assertEqual(result, optimize(result, FLAG))
        self.assertEqual(result, optimize(optimize(self.original), FLAG))

    def test_source_locations(self):
        output = optimize(self.original, FLAG, "--mlir-print-debuginfo")
        self.assertEqual(output.rstrip("\n") + "\n", self.measured)

    def test_other_kernel_name_and_ssa(self):
        renamed = self.original.replace("@fused_moe_kernel", "@renamed").replace("%161", "%leftStage")
        expected = self.measured.replace("@fused_moe_kernel", "@renamed")
        self.assertEqual(optimize(renamed, FLAG), optimize(expected))

    def test_decline(self):
        for old, new in [
            ("scf.if %135", "scf.if %22"),  # The condition now depends on a load.
            ("cuda:90", "cuda:89"),
            ("ttg.async_wait {num = 0", "ttg.async_wait {num = 1"),
            ("pendings = 0", "pendings = 1"),
            ("ttg.local_alloc :", "ttg.local_alloc {alignment = 1024 : i32} :"),
            ("ttg.local_alloc :", "ttg.local_alloc {probe.unknown = 1 : i32} :"),
            ("ttg.async_commit_group tokens %171", "ttg.async_commit_group"),
        ]:
            with self.subTest(new=new):
                changed = self.original.replace(old, new, 1)
                self.assertNotEqual(self.original, changed)
                self.assertEqual(optimize(changed), optimize(changed, FLAG))

    def test_explicit_lifetime(self):
        lines = self.original.splitlines(keepends=True)
        del lines[next(i for i, l in enumerate(lines) if "ttg.local_dealloc" in l)]
        changed = "".join(lines)
        self.assertEqual(optimize(changed), optimize(changed, FLAG))

    def test_unbranched(self):
        text = (REFERENCE / "mlir.ttgir").read_text()
        self.assertEqual(optimize(text), optimize(text, FLAG))


if __name__ == "__main__":
    unittest.main()
