// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Host-only replay of the SM90 make_ttgir pass order in Triton v3.7.1.
// This can be compared to the native TTGIR saved with each measured launch.
#include "mlir/Pass/PassManager.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"

using namespace mlir;
namespace nv = mlir::triton::nvidia_gpu;

static void lower(OpPassManager &pm) {
  using namespace mlir::triton;
  using namespace mlir::triton::gpu;
  constexpr int stages = 3;
  pm.addPass(createConvertTritonToTritonGPU({"cuda:90", 4, 32, 1}));
  pm.addPass(createTritonGPUCoalesce());
  pm.addPass(createTritonGPUF32DotTC({true}));
  pm.addPass(nv::createTritonNvidiaGPUPlanCTAPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(createTritonGPUOptimizeThreadLocality());
  pm.addPass(createTritonGPUAccelerateMatmul());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(createTritonGPUOptimizeDotOperands({true}));
  pm.addPass(nv::createTritonNvidiaGPUOptimizeDescriptorEncodingPass());
  pm.addPass(createTritonLoopAwareCSE());
  pm.addPass(createTritonGPUFuseNestedLoops());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createTritonLoopInvariantCodeMotion());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createTritonGPUCombineTensorSelectAndIf());
  pm.addPass(createNVGPUWarpSpecialization({stages, false}));
  pm.addPass(createTritonGPUAssignLatencies({stages}));
  pm.addPass(createTritonGPUScheduleLoops());
  pm.addPass(createTritonGPUPipeline({stages, false}));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createTritonLoopAwareCSE());
  pm.addPass(createTritonGPUPrefetch());
  pm.addPass(createTritonGPUOptimizeDotOperands({true}));
  pm.addPass(createTritonGPUCoalesceAsyncCopy());
  pm.addPass(nv::createTritonNvidiaGPUOptimizeTMemLayoutsPass());
  pm.addPass(nv::createTritonNvidiaGPUTMALoweringPass());
  pm.addPass(createTritonGPURemoveLayoutConversions());
  pm.addPass(nv::createTritonNvidiaGPUInterleaveTMemPass());
  pm.addPass(createTritonGPUReduceDataDuplication());
  pm.addPass(createTritonGPUReorderInstructions());
  pm.addPass(createTritonLoopAwareCSE());
  pm.addPass(createSymbolDCEPass());
  nv::TritonGPUFenceInsertionOptions fence;
  fence.computeCapability = 90;
  pm.addPass(nv::createTritonGPUFenceInsertion(fence));
  pm.addPass(nv::createTritonNvidiaGPUMMALoweringPass());
  pm.addPass(createSCCPPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
}

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                  nv::TritonNvidiaGPUDialect, triton::nvws::NVWSDialect>();
  PassPipelineRegistration<> pipeline(
      "sm90-ttgir", "Lower TTIR with four warps and three stages", lower);
  return failed(MlirOptMain(argc, argv, "TMA lowering test\n", registry));
}
