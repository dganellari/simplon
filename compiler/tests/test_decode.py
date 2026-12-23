# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Direct-route addressing, numerical order and SM90 lowering contracts."""
from itertools import product
import os
from pathlib import Path
import re
import unittest

from generate_decode import Decode
from compile_decode import check_ptx, signature
from simplon.pipeline import Declined, Tools

BIN = Path(os.getenv("SIMPLON_TOOLS", Path(__file__).resolve().parents[2] / "passes/.local"))
TOOLS = Tools(BIN / "tma-scale-opt", BIN / "tma-lower")


def cases():
    for op, tma, (rows, cols) in product(("w13", "w2"), (False, True), ((32, 8), (64, 8), (64, 16))):
        yield Decode(op, tma, rows, cols)


class DirectRoutes(unittest.TestCase):
    def test_bad_parameters(self):
        for args in [("w3",), ("w13", 1), ("w2", False, 32, 16), ("w2", False, 128)]:
            with self.assertRaises(ValueError):
                Decode(*args)
        for m in (0, True, 7, 9):
            with self.assertRaises(ValueError):
                Decode("w13").blocks(m)

    def test_address_contract(self):
        for spec in cases():
            text = spec.emit()
            k, n, top = spec.shape
            constants = {key: int(v) for key, v in re.findall(
                r"%(\w+) = arith.constant (\d+) : i32", text)}
            self.assertEqual(constants["steps"], k//32)
            self.assertEqual(constants["width"], k)
            self.assertEqual(constants["outputs"], n)
            self.assertEqual(constants["top"], top)
            self.assertEqual(constants["groups"], spec.rows//32)
            self.assertIn("%xoff = arith.muli %token, %width", text)
            self.assertIn("%group = arith.muli %slab, %groups", text)
            self.assertIn("%ws = arith.muli %group, %steps", text)
            self.assertIn("%start = arith.addi %offset, %n", text)
            if spec.tma:
                self.assertIn("%w[%expert, %n, %k]", text)
            else:
                self.assertEqual(constants["pitch"], spec.rows * k)
            for m in (1, 8):
                for pid in range(spec.blocks(m)):
                    route, band = divmod(pid, constants["bands"])
                    first = band * constants["tile"]
                    self.assertEqual(route*n + first, pid*spec.rows)
                    self.assertLess(route//top, m*10//top)
                    for expert in (0, 511):
                        slab = expert*constants["bands"] + band
                        end = (slab+1)*spec.rows*k-1
                        self.assertLess(end, 2**31)
                        self.assertEqual(end, ((expert*n+first+spec.rows)*k)-1)
                        self.assertEqual((slab+1)*constants["groups"]*constants["steps"],
                                         (expert*n+first+spec.rows)//32*(k//32))
                self.assertEqual(spec.blocks(m)*spec.rows, m*10*n)

    def test_rounding_and_scale_groups(self):
        for spec in cases():
            text = spec.emit("3.8.0")
            self.assertEqual(text.count("tt.load %pb"), spec.rows//32)
            self.assertIn("%scaled_a = arith.mulf %dot, %ax", text)
            self.assertIn("%scaled = arith.mulf %scaled_a, %bx", text)
            self.assertEqual(text.count("arith.truncf"), 1)
            self.assertEqual("%weighted =" in text, spec.op == "w2")
            if spec.op == "w2":
                self.assertIn("arith.mulf %sum, %factor", text)
                self.assertIn("arith.truncf %weighted", text)
            self.assertIn("tt.store %dest, %bf, %mask", text)
            self.assertNotIn("tt.load %px,", text)
            self.assertEqual(len(signature(spec)), 7)
            self.assertNotIn("$", text)
            self.assertEqual("!tt.tensordesc<1x" in text, spec.tma)
            with self.assertRaises(Declined):
                spec.pipeline("3.8.0").run("ttir", text.replace("%top", "%wrong"), None)

    def test_precision_checks(self):
        for spec in cases():
            with self.assertRaises(Declined):
                check_ptx(spec, "mma.sync.aligned")
            with self.assertRaises(Declined):
                spec.pipeline("3.8.0").run("ttgir", "tt.dot", None)

    @unittest.skipUnless(TOOLS.lower.is_file(), "Needs local Triton 3.7.1 lowering tools")
    def test_lower_all(self):
        for spec in cases():
            spec.pipeline().replay(spec.emit(), TOOLS)
