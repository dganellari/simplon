# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Run with GDN_OPT pointing at the built optimizer."""

import os
import subprocess
import unittest

from region import ABI, TARGET, Region, optimize


class TestForward(unittest.TestCase):
    def setUp(self):
        self.tool = os.environ["GDN_OPT"]
        self.ir = Region(5, 16, 24, 3).module()

    def unchanged(self, ir):
        canonical = subprocess.run(
            [self.tool], input=ir, text=True, capture_output=True, check=True
        ).stdout
        self.assertEqual(optimize(self.tool, ir), canonical)

    def test_strides(self):
        for shape in [Region(5, 16, 24, 3), Region(7, 64, 32, 1)]:
            out = optimize(self.tool, shape.module())
            for op in ("alloc", "copy", "dealloc"):
                self.assertNotIn(f"memref.{op}", out)
            self.assertEqual(out.count("memref.subview"), 5)
            self.assertEqual(out.count("memref.cast"), 5)
            self.assertEqual(out.count(f"call @{TARGET}"), 1)
            self.assertEqual(optimize(self.tool, out), out)

    def test_untrusted_or_unrelated(self):
        for a, b in (
            ("simplon.mixed_decode", "other.mode"),
            ("simplon.readonly_nocapture", "other.interface"),
            (TARGET, "another_consumer"),
        ):
            self.unchanged(self.ir.replace(a, b))

    def test_alignment_promise(self):
        aligned = self.ir.replace(
            "(" + ABI + ", " + ABI + ",",
            "(" + ABI + ", " + ABI + " {llvm.align = 64 : i64},",
            1,
        )
        self.unchanged(
            aligned.replace(
                "%p1 = memref.alloc() :",
                "%p1 = memref.alloc() {alignment = 64 : i64} :",
            )
        )

    def test_escape_and_write(self):
        for x, t in (
            ("%in0", "memref<5x56xbf16>"),
            ("%p0", "memref<5x16xbf16>"),
            ("%a2", ABI),
        ):
            ir = f"func.func private @opaque({t})\n" + self.ir
            self.unchanged(
                ir.replace(
                    "  %s4 =", f"  func.call @opaque({x}) : ({t}) -> ()\n  %s4 ="
                )
            )
        # Reusing a temporary for two inputs also blocks the entire rewrite.
        self.unchanged(self.ir.replace("(%a0, %a1,", "(%a1, %a1,"))

    def test_wrong_layout_or_size(self):
        self.unchanged(Region(1, 16, 24, 3).module())
        # Only the last operand has a non-unit inner stride.
        self.unchanged(
            self.ir.replace("[0, 0] [5, 3] [1, 1]", "[0, 0] [5, 3] [1, 2]").replace(
                "strided<[6, 1]>", "strided<[6, 2]>"
            )
        )
        bad = self.ir.splitlines()
        for i, line in enumerate(bad):
            if any(name in line for name in ("%s4", "%p4")):
                bad[i] = line.replace("[5, 3]", "[4, 3]").replace(
                    "5x3xbf16", "4x3xbf16"
                )
        self.unchanged("\n".join(bad))

    def test_invalid_import(self):
        for n in (0, -1, True, 2**31):
            with self.assertRaises(ValueError):
                Region(n, 16, 24, 3)


if __name__ == "__main__":
    unittest.main()
