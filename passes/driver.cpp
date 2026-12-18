// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

void registerUniformScalePass();
void registerShareBuffersPass();

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry
      .insert<mlir::triton::TritonDialect, mlir::triton::gpu::TritonGPUDialect,
              mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect>();
  mlir::registerCanonicalizer();
  registerUniformScalePass();
  registerShareBuffersPass();
  return mlir::failed(mlir::MlirOptMain(
      argc, argv, "Triton uniform scale optimizer\n", registry));
}
