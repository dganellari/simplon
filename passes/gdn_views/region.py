# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Build normalized input packing IR for one split, non-speculative decode.

The frontend must establish that the consumer reads logical elements only,
that its writes are disjoint and that each source remains live until use.
This offline importer does not infer those facts from kernel names.
"""

import subprocess
from dataclasses import dataclass

ABI = "memref<?x?xbf16, strided<[?, 1], offset: ?>>"
TARGET = "simplon_gdn_read_v1"


@dataclass(frozen=True)
class Region:
    rows: int
    key_width: int
    value_width: int
    heads: int

    def __post_init__(self):
        if any(
            type(n) is not int or n <= 0 or n > 2**31 - 1
            for n in (self.rows, self.key_width, self.value_width, self.heads)
        ):
            raise ValueError("Invalid input shape")
        if max(self.widths) * self.rows > 2**31 - 1:
            raise ValueError("Packed region exceeds the importer limit")

    @property
    def widths(self):
        return 2 * self.key_width + self.value_width, 2 * self.heads

    @property
    def slices(self):
        k, v, h = self.key_width, self.value_width, self.heads
        # The gate projection stores B before A. The consumer expects A, B.
        return ((0, 0, k), (0, k, k), (0, 2 * k, v), (1, h, h), (1, 0, h))

    def inputs(self):
        return [f"memref<{self.rows}x{n}xbf16>" for n in self.widths]

    def module(self):
        tensors = self.inputs()
        parameters = ", ".join(f"%in{i}: {t}" for i, t in enumerate(tensors))
        args = ", ".join([ABI] * len(self.slices))
        lines = [
            f"func.func private @{TARGET}({args}) attributes {{simplon.readonly_nocapture}}",
            f"func.func @run({parameters}) attributes {{simplon.mixed_decode}} {{",
        ]
        free = []
        for i, (src, start, size) in enumerate(self.slices):
            pitch = self.widths[src]
            offset = f", offset: {start}" if start else ""
            base = f"{self.rows}x{size}xbf16"
            view = f"memref<{base}, strided<[{pitch}, 1]{offset}>>"
            compact = f"memref<{base}>"
            lines += [
                (
                    f"  %s{i} = memref.subview %in{src}[0, {start}] "
                    f"[{self.rows}, {size}] [1, 1] : {tensors[src]} to {view}"
                ),
                f"  %p{i} = memref.alloc() : {compact}",
                f"  memref.copy %s{i}, %p{i} : {view} to {compact}",
                f"  %a{i} = memref.cast %p{i} : {compact} to {ABI}",
            ]
            free.append(f"  memref.dealloc %p{i} : {compact}")
        operands = ", ".join(f"%a{i}" for i in range(len(self.slices)))
        lines.append(f"  func.call @{TARGET}({operands}) : ({args}) -> ()")
        return "\n".join(lines + free + ["  return", "}", ""])


def optimize(tool, text):
    return subprocess.run(
        [tool, "--simplon-forward-gdn-views", "--verify-each"],
        input=text,
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    ).stdout
