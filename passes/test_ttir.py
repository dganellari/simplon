# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Run the registered pass, including real MLIR constant folding of its guard."""
import os
from pathlib import Path
import re
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
OPT = os.environ.get("SCALE_OPT", HERE / ".local/uniform-scale-opt")
CAPTURE = Path(os.environ["SCALE_CAPTURE"]) if os.getenv("SCALE_CAPTURE") else None
DENSE = (HERE / "dense.ttir").read_text()
FLAG = "--tt-version-uniform-scale"


def optimize(text, *flags):
    proc = subprocess.run([OPT, *flags], input=text, text=True, capture_output=True)
    if proc.returncode:
        raise AssertionError(proc.stderr[:2000])
    return proc.stdout


def specialize(text, pid, columns, group):
    for name, val in (("id", pid), ("columns", columns), ("group", group)):
        key = "%" + name
        text = text.replace(key + ": i32", key + "_arg: i32", 1)
        text = text.replace("%zero =", f"{key} = arith.constant {val} : i32\n    %zero =", 1)
    return text


@unittest.skipUnless(os.getenv("SCALE_OPT") or Path(OPT).is_file(), "Build uniform-scale-opt first")
class RegisteredPass(unittest.TestCase):
    def test_dynamic_group(self):
        out = optimize(DENSE, FLAG)
        self.assertEqual(out.count("scf.if"), 1)
        self.assertEqual(out.count("scf.for"), 2)
        self.assertEqual(out.count("tt.dot"), 2)
        self.assertIn("arith.cmpi eq", out.split("scf.if")[0])
        fast, slow = out.split("} else {")
        self.assertRegex(fast, r"tt.load %\w+ : !tt.ptr<f32>")
        self.assertRegex(slow, r"tt.load %\w+ : tensor<64x!tt.ptr<f32>>")
        self.assertEqual(out, optimize(out, FLAG))

    def test_fold_guard(self):
        for pid, n, group, fast in [
            (0, 64, 64, True), (1, 128, 64, True), (0, 112, 64, True),
            (1, 112, 64, False), (2, 128, 64, False), (0, 16, 64, False),
            (-1, 128, 64, False), (1, 128, 32, False), (1, 128, 128, False),
            (33554431, 2147483647, 64, False), (33554432, 128, 64, False),
        ]:
            with self.subTest(pid=pid, n=n, group=group):
                out = optimize(specialize(DENSE, pid, n, group), FLAG, "--canonicalize")
                self.assertNotIn("scf.if", out)
                self.assertEqual(out.count("tt.load"), 1)
                self.assertEqual(bool(re.search(r"tt.load %\w+ : !tt.ptr<f32>", out)), fast)

    def test_skip(self):
        for old, new in [
            ("tt.load %p :", "tt.load %p {isVolatile = true} :"),
            ("tt.load %p :", "tt.load %p cacheModifier = ca :"),
            ("tt.load %p :", "tt.load %p {probe.extra = 1 : i32} :"),
            ("%scl = tt.load %p :", "%mask = arith.constant dense<true> : tensor<64xi1>\n    %scl = tt.load %p, %mask :"),
            ("start = 0 : i32, end = 64", "start = 1 : i32, end = 65"),
            ("arith.muli %id, %width", "arith.muli %id, %step"),
            ("arith.divsi %wrap, %q", "arith.divsi %sum, %q"),
            ("%row =", "%also = arith.addf %scl, %scl : tensor<64xf32>\n    %row ="),
            ("f8E4M3FN", "f16"),
        ]:
            with self.subTest(new=new):
                variant = DENSE.replace(old, new)
                self.assertNotEqual(variant, DENSE)
                self.assertEqual(optimize(variant), optimize(variant, FLAG))

    @unittest.skipUnless(CAPTURE, "Set SCALE_CAPTURE for full vLLM capture")
    def test_capture(self):
        text = CAPTURE.read_text()
        out = optimize(text, FLAG)
        self.assertEqual(out.count("scf.if"), 1)
        self.assertEqual(out.count("scf.for"), 2)
        self.assertEqual(out.count("tt.dot"), 2)
        self.assertEqual(out, optimize(out, FLAG))
        self.assertEqual(optimize(optimize(text), FLAG), out)
        self.assertIn("arith.cmpi sle", out.split("scf.if")[0])
        fast, slow = out.split("} else {")
        self.assertRegex(fast, r"tt.load %\w+ : !tt.ptr<f32>")
        self.assertRegex(slow, r"tt.load %\w+ : tensor<128x!tt.ptr<f32>>")
        for part in (fast, slow):
            self.assertRegex(part, r"tt.load .*tensor<64x!tt.ptr<f32>>")

    def test_wrap_counterexample(self):
        self.assertEqual({(896 + i) % 1008 // 128 for i in range(128)}, {0, 7})
        for w in (16, 32, 64, 128, 256):
            for n in (w, w + 1, 2*w-1, 2*w, 1008, 1024):
                for start in range(0, n, w):
                    if start + w <= n:
                        self.assertEqual({(start+i) % n // w for i in range(w)}, {start // w})


if __name__ == "__main__":
    unittest.main()
