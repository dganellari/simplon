# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Generate a direct routed matrix-vector product in Triton MLIR for SM90."""
from dataclasses import dataclass
from pathlib import Path
from string import Template

from simplon.pipeline import Pipeline, Verifier, Declined

TEMPLATE = Path(__file__).resolve().parents[1] / "kernels/decode.ttir.in"
DESCRIPTORS = {
    "3.7.1": "!tt.tensordesc<tensor<1x{rows}x32xf8E4M3FN>>",
    "3.8.0": "!tt.tensordesc<1x{rows}x32xf8E4M3FN>",
}
ABI = """,
      %dim0: i32, %dim1: i32, %dim2: i32, %stride0: i64, %stride1: i64, %stride2: i64"""
SINGLE = """        %pb = tt.addptr %wsc, %i : !tt.ptr<f32>, i32
        %sb = tt.load %pb : !tt.ptr<f32>
        %bx = tt.splat %sb : f32 -> tensor<32x${cols}xf32>"""
DOUBLE = """        %pb = tt.addptr %wsc, %i : !tt.ptr<f32>, i32
        %pb2 = tt.addptr %pb, %steps : !tt.ptr<f32>, i32
        %sb = tt.load %pb : !tt.ptr<f32>
        %sb2 = tt.load %pb2 : !tt.ptr<f32>
        %cut = arith.constant dense<32> : tensor<64xi32>
        %lo = arith.cmpi ult, %rid, %cut : tensor<64xi32>
        %slo = tt.splat %sb : f32 -> tensor<64xf32>
        %shi = tt.splat %sb2 : f32 -> tensor<64xf32>
        %sv = arith.select %lo, %slo, %shi : tensor<64xi1>, tensor<64xf32>
        %sx1 = tt.expand_dims %sv {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
        %bx = tt.broadcast %sx1 : tensor<64x1xf32> -> tensor<64x${cols}xf32>"""
POINTERS = """      %pitch = arith.constant $pitch : i32
      %off = arith.muli %slab, %pitch : i32
      %wp = tt.addptr %w, %off : !tt.ptr<f8E4M3FN>, i32
      %strides = tt.splat %width : i32 -> tensor<${rows}xi32>
      %rows = arith.muli %rid, %strides : tensor<${rows}xi32>
      %rows1 = tt.expand_dims %rows {axis = 1 : i32} : tensor<${rows}xi32> -> tensor<${rows}x1xi32>
      %rows2 = tt.broadcast %rows1 : tensor<${rows}x1xi32> -> tensor<${rows}x32xi32>
      %cols1 = tt.expand_dims %idx {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
      %cols2 = tt.broadcast %cols1 : tensor<1x32xi32> -> tensor<${rows}x32xi32>
      %offsets = arith.addi %rows2, %cols2 : tensor<${rows}x32xi32>
      %wb = tt.splat %wp : !tt.ptr<f8E4M3FN> -> tensor<${rows}x32x!tt.ptr<f8E4M3FN>>
      %weights = tt.addptr %wb, %offsets : tensor<${rows}x32x!tt.ptr<f8E4M3FN>>, tensor<${rows}x32xi32>"""
LOAD = """        %kk = tt.splat %k : i32 -> tensor<${rows}x32xi32>
        %wptr = tt.addptr %weights, %kk : tensor<${rows}x32x!tt.ptr<f8E4M3FN>>, tensor<${rows}x32xi32>
        %block = tt.load %wptr : tensor<${rows}x32x!tt.ptr<f8E4M3FN>>"""
TMA = """        %block = tt.descriptor_load %w[%expert, %n, %k] : $desc -> tensor<${rows}x32xf8E4M3FN>"""
WEIGHT = """      %pp = tt.addptr %prob, %route : !tt.ptr<f32>, i32
      %p = tt.load %pp : !tt.ptr<f32>
      %factor = tt.splat %p : f32 -> tensor<${rows}x${cols}xf32>
      %weighted = arith.mulf %sum, %factor : tensor<${rows}x${cols}xf32>"""


@dataclass(frozen=True)
class Decode:
    op: str
    tma: bool = False
    rows: int = 32
    cols: int = 8

    def __post_init__(self):
        if type(self.rows) is not int or self.rows not in (32, 64):
            raise ValueError("Expected a 32 or 64 output band")
        if type(self.cols) is not int or self.cols not in ((8, 16) if self.rows == 64 else (8,)):
            raise ValueError("Unsupported dot shape")
        if self.op not in ("w13", "w2") or type(self.tma) is not bool:
            raise ValueError("Unsupported expert projection")

    @property
    def shape(self):
        # input width, output width, routes per input row
        return (2560, 320, 10) if self.op == "w13" else (160, 2560, 1)

    @property
    def name(self):
        return "decode_" + self.op + f"_n{self.rows}x{self.cols}" + ("_tma" if self.tma else "_ptr")

    def blocks(self, tokens):
        if type(tokens) is not int or tokens not in (1, 8):
            raise ValueError("Expected one or eight tokens")
        return tokens * 10 * (self.shape[1] // self.rows)

    def emit(self, version="3.7.1"):
        if version not in DESCRIPTORS:
            raise Declined("Unverified descriptor ABI")
        width, outputs, top = self.shape
        desc = DESCRIPTORS[version].format(rows=self.rows)
        return Template(TEMPLATE.read_text()).substitute(
            name=self.name, rows=self.rows, cols=self.cols, groups=self.rows//32,
            bands=outputs//self.rows, outputs=outputs, width=width,
            steps=width//32, top=top,
            weight_type=desc+ABI if self.tma else "!tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}",
            weight_base="" if self.tma else Template(POINTERS).substitute(pitch=self.rows*width, rows=self.rows),
            weight_load=Template(TMA if self.tma else LOAD).substitute(desc=desc, rows=self.rows),
            load_scale=Template(SINGLE if self.rows == 32 else DOUBLE).substitute(cols=self.cols),
            apply_weight=Template(WEIGHT).substitute(rows=self.rows, cols=self.cols) if self.op == "w2" else "",
            answer="%weighted" if self.op == "w2" else "%sum")

    def pipeline(self, version="3.7.1"):
        return Pipeline(self.name, (DecodeCheck("ttir", self, version),
                                    DecodeCheck("ttgir", self, version)))


@dataclass(frozen=True)
class DecodeCheck(Verifier):
    stage: str
    spec: Decode
    version: str
    name = "decode-contract"

    def verify(self, text, tools):
        if self.stage == "ttir":
            if text != self.spec.emit(self.version):
                raise Declined("Unexpected decode source")
            return
        want_group = self.spec.rows == 64 and (self.spec.cols == 16 or self.version == "3.8.0")
        marker = "ttng.warp_group_dot " if want_group else "tt.dot "
        dtype = "xf8E4M3FN" if want_group else "xf16"
        if ("@" + self.spec.name + "(" not in text or not any(
                marker in line and dtype in line for line in text.splitlines())):
            raise Declined("Unexpected matrix operation or precision")
