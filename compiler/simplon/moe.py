# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""GLM FP8 MoE contracts for the first measured SM90 prefill shape."""
from dataclasses import dataclass
from enum import Enum
import re

from .pipeline import Declined, Pipeline, Verifier, digest

# Canonical tma-scale-opt output, excluding debug locations. The V input uses
# vector scales. C is the compiler result. T is the manual scalar control.
# Reproduce every pin with the replay command and the recorded IR archive.
PINS = {
    "w13": {
        "V": ("1eee5921fe3ff2d15115dac3a0ab083f3a68683f9849884ee11921fc5249f6e1",
              "130f290aa5db3d4a3295e6c7ebe34e52d7b5779e92192f0c3282e32da44315d5"),
        "C": ("d537c421dc0e241bf02fbf31241b3b2f319ff468c7c69e380766736ca341c125",
              "f652e3ad5d01ce8c3f2277f07cfcb0c3d42c5519403dd94c262db577ae506b61"),
        "C_direct": (None, "0900a80a0425a6f021fb35952e4650c4f7192547e4a8a18c6d286119a0c70b8a"),
        "C_warp": (None, "32b3401bace34879675d02900a48d2f26450fb2e773c8b75c9438a077a8c8063"),
        "T": ("12f9abf007fc41a4d1158c550203bca74e18e6afbe8c52f2c895dd31af6f97c8",
              "05021cfda5079662ca2ca0db4cb2b9b98a3bca1470c235a8aaf952ba0013a5a7"),
        "T_direct": (None, "3134c945e62441a01048a449189874eddf2cb98df83ae0d8cbcb3dd3db6ab946"),
        "T_warp": (None, "f767fdeeeb2278aa483d2484c47ed5e57d242752999f40f32b00d8f8357c594d"),
    },
    "w2": {
        "V": ("ccdfb31b421a086656557f744857bcd2a2b47ac398396d2c67bd10f30b4c7142",
              "e6bc13b16e34faa376c7ab4fb8ad7006ad017fa11e5b08d36d3cd954b102ec21"),
        "C": ("7b32e957e276a91a605aa268ca87be207a10e8b36c78b024d7da8e0df0111f82",
              "a4a230e9849a62a95081476095ebce502f42ee07abc738e62d197ea18823ef1a"),
        "C_direct": (None, "ac01a83fe05102de5a90d4440c40e5c1b79bc01ab6ba58a7c86494788c82002b"),
        "C_warp": (None, "5f31867044ea0cdd7ae8ce7a572587e48f52a87f381886e6b135c514515c1255"),
        "T": ("242105b3e8b5f71be90bd4287a9f18f7c3b9a3066e9e55120409e01a50269db3",
              "5c7f78841c763ab6d5e6c4fd7105e178f01f2ddd51b6c03711e738420fa3f21f"),
        "T_direct": (None, "655f45cbc5c82e835f52f8f64ec0777aac748921a2471d0aae952fa905be970e"),
        "T_warp": (None, "a489b4cff575196c376228ce1976dd934c11586f2e4c794158e069099e9b6954"),
    },
}


class Projection(Enum):
    W13 = "w13"
    W2 = "w2"

    @property
    def dimensions(self):
        return (1024, 4096) if self is Projection.W13 else (4096, 512)

    @property
    def grid(self):
        return (5536,) if self is Projection.W13 else (22144,)

    def pin(self, variant, stage):
        return PINS[self.value][variant][("ttir", "ttgir").index(stage)]


@dataclass(frozen=True)
class Match(Verifier):
    projection: Projection
    variant: str
    stage: str

    @property
    def name(self):
        return "verify-" + self.variant

    def verify(self, text, tools):
        if digest(tools.mlir(text)) != self.projection.pin(self.variant, self.stage):
            raise Declined(f"Unexpected {self.projection.value} {self.variant} {self.stage}")


@dataclass(frozen=True)
class ScalarScale:
    projection: Projection
    stage = "ttir"
    name = "tt-specialize-tma-scale"

    def apply(self, text, tools):
        # The module fingerprint fixes the ABI. The descriptor expands into
        # seven parameters. Only w2 supplies a router-weight pointer.
        index = 15 if self.projection is Projection.W13 else 16
        flag = (f"--{self.name}=grid-x={self.projection.grid[0]} n={self.projection.dimensions[0]} "
                f"em=44256 n-arg={index} em-arg={index+2}")
        return tools.mlir(text, flag, "--mlir-print-debuginfo")


@dataclass(frozen=True)
class Store:
    name: str
    stage = "ttgir"

    def apply(self, text, tools):
        # The preceding Match fixes all uses of this layout including the
        # zero-fill exit. Work with stable SSA numbers from the MLIR printer.
        gpu = tools.mlir(text)
        if self.name == "warp":
            before = "sizePerThread = [1, 8], threadsPerWarp = [2, 16]"
            if gpu.count(before) != 1:
                raise Declined("Unexpected output layout")
            gpu = gpu.replace(before, "sizePerThread = [2, 8], threadsPerWarp = [8, 4]")
        elif self.name == "direct":
            # Reuse the read of the same token indices in the accumulator layout.
            # Its definition precedes all users of the redundant read.
            loads = re.findall(r"^    (%\d+) = tt.load %\d+ : tensor<64x!tt.ptr<i32>, "
                               r"#ttg.slice<\{dim = 1, parent = (#\w+)\}>>$", gpu, re.M)
            conversion = re.findall(r"^    (%\d+) = ttg.convert_layout (%\d+) : "
                                    r"tensor<64x128xbf16, #mma> -> tensor<64x128xbf16, #blocked1>$",
                                    gpu, re.M)
            if [x[1] for x in loads] != ["#blocked1", "#blocked", "#mma"] or len(conversion) != 1:
                raise Declined("Unexpected index loads or conversion")
            for old, replacement in ((loads[0][0], loads[2][0]), conversion[0]):
                gpu = re.sub(r"^    " + old + r" = [^\n]+\n", "", gpu, flags=re.M)
                gpu = re.sub(old + r"\b", replacement, gpu)
            gpu = re.sub(r"^#blocked1 = [^\n]+\n", "", gpu, flags=re.M).replace("#blocked1", "#mma")
        else:
            raise ValueError(self.name)
        return tools.mlir(gpu)


def plan(projection, scales, store="original"):
    """Construct a checked pass sequence for one projection and one launch."""
    if not isinstance(projection, Projection) or scales not in ("vector", "manual", "compiler"):
        raise ValueError("Invalid projection or scale strategy")
    if store not in ("original", "warp", "direct") or (scales == "vector" and store != "original"):
        raise ValueError("Store variants require a scalar scale path")
    source = "T" if scales == "manual" else "V"
    passes = [Match(projection, source, "ttir")]
    if scales == "compiler":
        passes.extend((ScalarScale(projection), Match(projection, "C", "ttir")))
        source = "C"
    passes.append(Match(projection, source, "ttgir"))
    if store != "original":
        passes.extend((Store(store), Match(projection, source + "_" + store, "ttgir")))
    return Pipeline("fp8_moe." + projection.value, tuple(passes))
