# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Execute packed and forwarded MLIR on the CPU with a checking consumer."""

import subprocess
import sys
from pathlib import Path

from region import ABI, TARGET, Region


def consumer(shape):
    args = ", ".join(f"%v{i}: {ABI}" for i in range(5))
    k, v, h = shape.key_width, shape.value_width, shape.heads
    # The independent reference uses column numbers in the two original rows.
    starts = [0, k, 2 * k, h, 0]
    widths = [k, k, v, h, h]
    body = [
        f"func.func private @{TARGET}({args}) {{",
        "%z = arith.constant 0 : index",
        "%one = arith.constant 1 : index",
        f"%n = arith.constant {shape.rows} : index",
    ]
    for i, (start, width) in enumerate(zip(starts, widths)):
        pitch = 2 * k + v if i < 3 else 2 * h
        body.append(f"""
    %w{i} = arith.constant {width} : index
    %pitch{i} = arith.constant {pitch} : index
    %base{i} = arith.constant {start} : index
    scf.for %r = %z to %n step %one {{
      scf.for %c = %z to %w{i} step %one {{
        %row = arith.muli %r, %pitch{i} : index
        %col = arith.addi %c, %base{i} : index
        %flat = arith.addi %row, %col : index
        %bits = arith.index_cast %flat : index to i16
        %x = memref.load %v{i}[%r, %c] : {ABI}
        %actual = arith.bitcast %x : bf16 to i16
        %ok = arith.cmpi eq, %actual, %bits : i16
        cf.assert %ok, "wrong BF16 bits at input {i}"
      }}
    }}""")
    return "\n".join(body + ["return", "}"])


def executable(ir, shape):
    # Link the test definition only after the optimizer has seen the external ABI.
    ir = "\n".join(
        consumer(shape) if f"func.func private @{TARGET}(" in line else line
        for line in ir.splitlines()
    )
    lines = [
        "func.func @main() -> i32 {",
        "%z = arith.constant 0 : index",
        "%one = arith.constant 1 : index",
        f"%n = arith.constant {shape.rows} : index",
    ]
    for i, (width, t) in enumerate(zip(shape.widths, shape.inputs())):
        lines.append(f"""
    %m{i} = memref.alloc() : {t}
    %w{i} = arith.constant {width} : index
    scf.for %r = %z to %n step %one {{
      scf.for %c = %z to %w{i} step %one {{
        %row = arith.muli %r, %w{i} : index
        %flat = arith.addi %row, %c : index
        %bits = arith.index_cast %flat : index to i16
        %x = arith.bitcast %bits : i16 to bf16
        memref.store %x, %m{i}[%r, %c] : {t}
      }}
    }}""")
    lines += [f"func.call @run(%m0, %m1) : ({', '.join(shape.inputs())}) -> ()"]
    lines += [f"memref.dealloc %m{i} : {t}" for i, t in enumerate(shape.inputs())]
    lines += ["%success = arith.constant 0 : i32", "return %success : i32", "}"]
    before, end = ir.rstrip().rsplit("}", 1)
    if end:
        raise ValueError("Malformed module")
    return before + "\n" + "\n".join(lines) + "\n}"


def run(tool, prefix, shape):
    libs = prefix / "lib"
    ext = "dylib" if sys.platform == "darwin" else "so"
    for flags in ([], ["--simplon-forward-gdn-views"]):
        source = subprocess.run(
            [tool, *flags],
            input=shape.module(),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        if source.count("memref.copy") != (0 if flags else 5):
            raise RuntimeError("Unexpected packing plan")
        llvm = subprocess.run(
            [
                prefix / "bin/mlir-opt",
                "--expand-strided-metadata",
                "--convert-scf-to-cf",
                "--lower-affine",
                "--convert-to-llvm",
                "--reconcile-unrealized-casts",
            ],
            input=executable(source, shape),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        result = subprocess.run(
            [
                prefix / "bin/mlir-cpu-runner",
                "-e",
                "main",
                "-entry-point-result=i32",
                f"-shared-libs={libs}/libmlir_c_runner_utils.{ext}",
            ],
            input=llvm.stdout,
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        if result.stdout.strip() != "0":
            raise ValueError(result.stdout)
    print(f"{shape}: packed and forwarded reads checked")


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Region(13, 16, 24, 3))
