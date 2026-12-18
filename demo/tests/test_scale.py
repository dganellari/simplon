# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Check the MLIR rewrite and independently enumerate the scale indices."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "build" / "scale-opt"
EXAMPLE = (ROOT / "examples" / "scale.mlir").read_text()


def optimize(text):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.mlir"
        path.write_text(text)
        return subprocess.check_output([str(OPT), str(path)], text=True, timeout=10)


def sample(width, columns, limit):
    text = EXAMPLE.replace("<4x", f"<{width}x").replace("x4xf", f"x{width}xf")
    return (text.replace("end = 4 :", f"end = {width} :")
            .replace("constant 4 :", f"constant {width} :")
            .replace("dense<4>", f"dense<{width}>")
            .replace("constant 8 :", f"constant {columns} :")
            .replace("upper = 2 :", f"upper = {limit} :"))


def indices(tile, width, columns):
    return [(tile * width + i) % columns // width for i in range(width)]


class ScaleRewrite(unittest.TestCase):
    def test_scalar_address_and_broadcast(self):
        result = optimize(EXAMPLE)
        self.assertNotIn('"tt.broadcast"', result)
        self.assertEqual(result.count('"tt.load"'), 1)
        # Check the live address chain as well as the type of the new load.
        pattern = (
            r'(%\w+) = arith.extsi %arg1 : i32 to i64\s+'
            r'(%\w+) = arith.muli \1, %arg2 : i64\s+'
            r'(%\w+) = "tt.addptr"\(%arg0, \2\) : [^\n]+\s+'
            r'(%\w+) = "tt.addptr"\(\3, %arg3\) : [^\n]+\s+'
            r'(%\w+) = "tt.load"\(\4\) : \(!tt.ptr<f32>\) -> f32\s+'
            r'(%\w+) = "tt.splat"\(\5\) : \(f32\) -> tensor<2x4xf32>\s+'
            r'return \6 : tensor<2x4xf32>')
        self.assertRegex(result, pattern)
        self.assertEqual(optimize(result), result)

    def test_all_addresses_for_accepted_tiles(self):
        for width in (2, 4, 32, 64, 128):
            for tiles in (1, 2, 8):
                cols = width * tiles
                with self.subTest(width=width, columns=cols):
                    result = optimize(sample(width, cols, tiles))
                    self.assertIn('"tt.load"', result)
                    self.assertIn('(!tt.ptr<f32>) -> f32', result)
                    for tile in range(tiles):
                        self.assertEqual(indices(tile, width, cols), [tile] * width)

    def test_partial_tile_needs_two_scales(self):
        self.assertEqual(indices(1, 4, 6), [1, 1, 0, 0])
        self.assertEqual(indices(7, 128, 1008), [7] * 112 + [0] * 16)
        for width, cols, tiles in [(4, 6, 2), (128, 1008, 8)]:
            self.assertIn('"tt.broadcast"', optimize(sample(width, cols, tiles)))

    def test_decline_unsafe_or_unrecognized_inputs(self):
        for old, new in [
            (" {proof.nonnegative_upper = 2 : i64}", ""),
            ("upper = 2 : i64", "upper = 2 : i32"),
            ("upper = 2", "upper = 3"),
            ("upper = 2", "upper = 0"),
            (" attributes {proof.readonly}", ""),
            ("dense<4>", "dense<2>"),
            ("constant 4 : i32", "constant 2 : i32"),
            ("constant 8 : i64", "constant 2147483648 : i64"),
            ("start = 0", "start = 1"),
            ('"tt.load"(%p)', '"tt.load"(%p) {isVolatile = true}'),
            ('"tt.load"(%p) : (tensor<4x!tt.ptr<f32>>)',
             '"tt.load"(%p, %k) : (tensor<4x!tt.ptr<f32>>, i32)'),
            ('%row =', '%also = arith.addf %scales, %scales : tensor<4xf32>\n  %row ='),
        ]:
            with self.subTest(change=new):
                self.assertIn(old, EXAMPLE)
                result = optimize(EXAMPLE.replace(old, new))
                self.assertIn('"tt.broadcast"', result)
                self.assertEqual(result.count('"tt.load"'), 1)
                self.assertNotIn("(!tt.ptr<f32>) -> f32", result)


if __name__ == "__main__":
    unittest.main()
