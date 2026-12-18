# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Test launch-specialized scalarization and the SM90 lowering of a measured TMA loop."""
import os
from pathlib import Path
import re
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
OPT = Path(os.environ.get("TMA_OPT", HERE / ".local/tma-scale-opt"))
LOWER = os.environ.get("TMA_LOWER")
VECTOR = Path(os.getenv("SIMPLON_VECTOR", HERE / ".local/vector"))
SCALAR = Path(os.getenv("SIMPLON_SCALAR", HERE / ".local/scalar"))
HAVE_IR = VECTOR.is_dir() and SCALAR.is_dir()
FLAG = "--tt-specialize-tma-scale"
SCALAR_LOAD = re.compile(r"tt.load %\w+ : !tt.ptr<f32>")


def specialize(n, em, grid, n_arg=16, em_arg=18):
    return f"{FLAG}=grid-x={grid} n={n} em={em} n-arg={n_arg} em-arg={em_arg}"


def run(text, *args, binary=OPT):
    p = subprocess.run([binary, *args], input=text, text=True, capture_output=True, timeout=30)
    if p.returncode:
        raise AssertionError(p.stderr[:1500])
    return p.stdout


def fixture(width=64, group=128, origin=None):
    # Keep the existing standalone dot fixture independent of a vLLM installation.
    s = (HERE / "dense.ttir").read_text()
    s = s.replace("tt.func private", "tt.func public")
    s = s.replace("%id: i32, %columns: i32", "%columns: i32, %em: i32")
    s = s.replace("%b: tensor<32x64xf8E4M3FN>", "%desc: !tt.tensordesc<tensor<32x64xf8E4M3FN>>")
    s = s.replace("%prod = tt.dot", """%b = tt.descriptor_load %desc[%zero, %origin] : !tt.tensordesc<tensor<32x64xf8E4M3FN>> -> tensor<32x64xf8E4M3FN>
      %prod = tt.dot""")
    s = s.replace("%origin = arith.muli %id, %width : i32", """%id = tt.get_program_id x : i32
    """ + (origin or "%origin = arith.muli %id, %width : i32"))
    s = s.replace("64", str(width))
    if group is not None:
        s = s.replace(f"%q = tt.splat %group : i32 -> tensor<{width}xi32>",
                      f"%q = arith.constant dense<{group}> : tensor<{width}xi32>")
    return s


@unittest.skipUnless(os.getenv("TMA_OPT") or OPT.is_file(), "Build the TMA optimizer first")
class ScaleProof(unittest.TestCase):
    def check_case(self, text, flag, expected):
        original = run(text)
        after = run(text, flag)
        if not expected:
            self.assertEqual(original, after)
            return
        self.assertRegex(after, SCALAR_LOAD)
        for op in ("scf.for ", "tt.descriptor_load ", "tt.dot "):
            self.assertEqual(after.count(op), 1)
        self.assertNotIn("scf.if ", after)
        self.assertEqual(run(after, flag), after)

    def test_oracle(self):
        # Compute the actual per-lane quotients including wrap, independently of the pass.
        for w in (32, 64, 128):
            for q in (w // 2, w, w + w // 2, 2 * w, 4 * w):
                for n in (4 * w, 4 * w - 1):
                    with self.subTest(w=w, q=q, n=n):
                        uniform = all(len({((pid * w + i) % n) // q for i in range(w)}) == 1
                                      for pid in range(4))
                        # The proof deliberately rejects even uniform wrapping tiles.
                        self.check_case(fixture(w, q), specialize(n, 256, 4, 1, 2),
                                        uniform and n >= 4 * w)

    def test_fallback(self):
        text, flag = fixture(), specialize(256, 32, 4, 1, 2)
        for variant in (fixture(group=None), fixture(group=0), fixture(group=-128),
                        text.replace("program_id x", "program_id y"),
                        text.replace("%id, %width", "%step, %width"),
                        text.replace("tt.load %p :", "tt.load %p {isVolatile = true} :"),
                        text.replace("tt.load %p :", "tt.load %p cacheModifier = ca :"),
                        text.replace("%scl = tt.load %p :", """%mask = arith.constant dense<true> : tensor<64xi1>
      %scl = tt.load %p, %mask :"""),
                        text.replace("%row =", "%extra = arith.addf %scl, %scl : tensor<64xf32>\n      %row ="),
                        text.replace("f8E4M3FN", "f16")):
            self.assertNotEqual(variant, text)
            self.check_case(variant, flag, False)
        for invalid in (FLAG, specialize(256, 32, 4, 0, 2), specialize(256, 32, 4, 1, 1),
                        specialize(256, 32, 4, 1, 99), specialize(256, 32, 65537, 1, 2),
                        specialize(256, 32, 0, 1, 2), specialize(256, -1, 4, 1, 2)):
            self.check_case(text, invalid, False)

    def test_signed_math(self):
        for start_id in (-1, 33554431, 33554432, 67108864):
            expr = f"""%idx = arith.constant {start_id} : i32
    %origin = arith.muli %idx, %width : i32"""
            self.check_case(fixture(origin=expr), specialize(2147483647, 32, 1, 1, 2), False)
        for op in ("divsi", "remsi"):
            expr = f"""%idx = arith.{op} %id, %zero : i32
    %origin = arith.muli %idx, %width : i32"""
            self.check_case(fixture(origin=expr), specialize(256, 32, 4, 1, 2), False)

    def test_real_last_group_and_both_projections(self):
        if not HAVE_IR:
            self.skipTest("Set SIMPLON_VECTOR and SIMPLON_SCALAR to recorded IR directories")
        tv = (VECTOR / "TV.ttir").read_text()
        self.check_case(tv, specialize(1024, 43744, 5472), True)
        for n in (1024, 4096):
            for em in (1, 64, 65, 2048, 2049, 44256):
                grid = (n // 128) * ((em + 63) // 64)
                self.check_case(tv, specialize(n, em, grid), True)
                self.check_case(tv, specialize(n, em, grid + 1), False)
        self.check_case(tv, specialize(1008, 43744, 5472), False)
        self.check_case(tv, specialize(1024, 43744, 5472, 16, 17), False)
        self.check_case((VECTOR / "PV.ttir").read_text(), specialize(1024, 43744, 5472), False)
        self.check_case((SCALAR / "fused_moe_kernel.ttir").read_text(), specialize(1024, 43744, 5472), False)

    @unittest.skipUnless(LOWER and HAVE_IR, "Set TMA_LOWER and provide the recorded IR")
    def test_sm90_pipeline(self):
        tv = (VECTOR / "TV.ttir").read_text()
        before = run(tv, "--sm90-ttgir", binary=LOWER)
        self.assertEqual(before, run((VECTOR / "TV.ttgir").read_text()))
        after = run(run(tv, specialize(1024, 43744, 5472)), "--sm90-ttgir", binary=LOWER)
        manual = run((SCALAR / "fused_moe_kernel.ttgir").read_text())
        self.assertRegex(after, SCALAR_LOAD)
        self.assertNotIn("tensor<128x!tt.ptr<f32>", after)
        conversion = r"ttg.convert_layout .* : tensor<128xf32,"
        self.assertRegex(before, conversion)
        self.assertNotRegex(after, conversion)
        for op, count in (("scf.for", 1), ("ttg.local_alloc", 3), ("ttg.local_dealloc", 3),
                          ("ttng.async_tma_copy_global_to_local", 3), ("ttng.init_barrier", 3),
                          ("ttng.barrier_expect", 3), ("ttng.inval_barrier", 3),
                          ("ttng.wait_barrier", 1), ("ttng.warp_group_dot", 1),
                          ("ttng.warp_group_dot_wait", 1), ("ttg.async_wait", 2)):
            for text in (before, after, manual):
                self.assertEqual(text.count(op + " "), count, op)

        def loop(text):
            # Different preheaders change temporary numbering. Keep types,
            # op order, operands, loop yields and all synchronization visible.
            names = {}
            body = text.split("scf.for ", 1)[1].split("\n    }", 1)[0]
            self.assertIn("scf.yield", body)
            return re.sub(r"%\d+", lambda m: "%" + str(names.setdefault(m[0], len(names))), body)
        self.assertEqual(loop(after), loop(manual))


if __name__ == "__main__":
    unittest.main()
