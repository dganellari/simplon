// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Synthetic tile of four columns. The launch contract limits %tile to 0 or 1.
func.func @scale(%base: !tt.ptr<f32>, %tile: i32 {proof.nonnegative_upper = 2 : i64},
                 %stride: i64, %k: i32) -> tensor<2x4xf32> attributes {proof.readonly} {
  %width = arith.constant 4 : i32
  %columns = arith.constant 8 : i64
  %divisor = arith.constant dense<4> : tensor<4xi64>
  %origin = arith.muli %tile, %width : i32
  %wide = arith.extsi %origin : i32 to i64
  %start = "tt.splat"(%wide) : (i64) -> tensor<4xi64>
  %range = "tt.make_range"() {start = 0 : i32, end = 4 : i32} : () -> tensor<4xi32>
  %lanes = arith.extsi %range : tensor<4xi32> to tensor<4xi64>
  %col = arith.addi %start, %lanes : tensor<4xi64>
  %n = "tt.splat"(%columns) : (i64) -> tensor<4xi64>
  %wrapped = arith.remsi %col, %n : tensor<4xi64>
  %group = arith.divsi %wrapped, %divisor : tensor<4xi64>
  %strides = "tt.splat"(%stride) : (i64) -> tensor<4xi64>
  %offset = arith.muli %group, %strides : tensor<4xi64>
  %bases = "tt.splat"(%base) : (!tt.ptr<f32>) -> tensor<4x!tt.ptr<f32>>
  %groups = "tt.addptr"(%bases, %offset) : (tensor<4x!tt.ptr<f32>>, tensor<4xi64>) -> tensor<4x!tt.ptr<f32>>
  %ks = "tt.splat"(%k) : (i32) -> tensor<4xi32>
  %p = "tt.addptr"(%groups, %ks) : (tensor<4x!tt.ptr<f32>>, tensor<4xi32>) -> tensor<4x!tt.ptr<f32>>
  %scales = "tt.load"(%p) : (tensor<4x!tt.ptr<f32>>) -> tensor<4xf32>
  %row = "tt.expand_dims"(%scales) {axis = 0 : i32} : (tensor<4xf32>) -> tensor<1x4xf32>
  %all = "tt.broadcast"(%row) : (tensor<1x4xf32>) -> tensor<2x4xf32>
  return %all : tensor<2x4xf32>
}
