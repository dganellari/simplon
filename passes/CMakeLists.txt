# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
cmake_minimum_required(VERSION 3.20)
project(UniformScale LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(MLIR REQUIRED CONFIG)
if(CMAKE_CROSSCOMPILING AND HOST_MLIR_TBLGEN)
  # The target package ships a Linux executable. TableGen runs on the build host.
  set_target_properties(mlir-tblgen PROPERTIES IMPORTED_LOCATION "${HOST_MLIR_TBLGEN}"
    IMPORTED_LOCATION_RELEASE "${HOST_MLIR_TBLGEN}")
endif()
if(NOT EXISTS "${TRITON_SOURCE}/include/triton/Dialect/Triton/IR/TritonOps.td")
  message(FATAL_ERROR "Set TRITON_SOURCE to a Triton 3.7.1 source tree")
endif()
set(TRITON_BUILD_PYTHON_MODULE OFF)
set(TRITON_BUILD_UT OFF)
set(TRITON_BUILD_PROTON OFF)
set(TRITON_OFFLINE_BUILD ON)
if(NOT APPLE)
  add_compile_options(-ffunction-sections -fdata-sections)
endif()
add_subdirectory("${TRITON_SOURCE}" triton EXCLUDE_FROM_ALL)
add_executable(uniform-scale-opt driver.cpp UniformScale.cpp)
add_dependencies(uniform-scale-opt TritonTableGen)
target_include_directories(uniform-scale-opt PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS}
  "${TRITON_SOURCE}/include" "${CMAKE_CURRENT_BINARY_DIR}/triton/include")
target_compile_options(uniform-scale-opt PRIVATE -fno-rtti)
target_link_libraries(uniform-scale-opt PRIVATE TritonNvidiaGPUIR MLIRMlirOptMain MLIRTransforms
  MLIRControlFlowDialect MLIRUBDialect MLIRTensorDialect)
# A partial Triton build needs the generated headers of the GPU dialects
# referenced by the TTIR verifier, even when no GPU lowering is requested.
set(gpu_headers TritonGPUCGAAttrIncGen TritonGPUTableGen TritonGPUAttrDefsIncGen
  TritonGPUOpsEnumsIncGen TritonGPUTypeInterfacesIncGen TritonGPUOpInterfacesIncGen)
add_dependencies(TritonNvidiaGPUIR ${gpu_headers})
add_dependencies(TritonIR ${gpu_headers})
add_dependencies(TritonGPUIR TritonNvidiaGPUTableGen TritonNvidiaGPUAttrDefsIncGen
  TritonNvidiaGPUOpInterfacesIncGen TritonNvidiaGPUTypesIncGen)
if(APPLE)
  target_link_options(uniform-scale-opt PRIVATE -Wl,-dead_strip)
else()
  target_link_options(uniform-scale-opt PRIVATE -Wl,--gc-sections)
endif()
# The GPU dialect verifiers use helpers from both of these translation units.
# Keep the standalone tool independent of the complete backend pass pipeline.
target_sources(uniform-scale-opt PRIVATE ShareBuffers.cpp
  "${TRITON_SOURCE}/lib/Analysis/Utility.cpp"
  "${TRITON_SOURCE}/lib/Dialect/TritonGPU/Transforms/Utility.cpp")
add_dependencies(uniform-scale-opt ${gpu_headers} TritonNvidiaGPUTableGen
  TritonNvidiaGPUAttrDefsIncGen TritonNvidiaGPUOpInterfacesIncGen TritonNvidiaGPUTypesIncGen)

# Optional local check of the SM90 pipeline. The cross-compiled optimizer
# does not need the NVIDIA lowering libraries.
if("nvidia" IN_LIST TRITON_CODEGEN_BACKENDS)
  # A partial build can omit TableGen headers used transitively by Hopper.
  # Generate those first so a clean standalone build also works in parallel.
  add_custom_target(tma-lower-headers)
  add_dependencies(tma-lower-headers NVWSAttrDefsIncGen NVWSTableGen NVWSTransformsIncGen
    NVHopperTransformsIncGen TritonNvidiaGPUTransformsIncGen GluonTableGen
    TritonInstrumentTableGen ProtonTableGen ProtonAttrDefsIncGen TritonTransformsIncGen
    TritonConversionPassIncGen TritonGPUTransformsIncGen TritonGPUConversionPassIncGen
    TritonCombineIncGen NVGPUTableGen NVGPUAttrDefsIncGen)
  add_executable(tma-lower EXCLUDE_FROM_ALL TmaLower.cpp)
  add_dependencies(tma-lower tma-lower-headers)
  target_include_directories(tma-lower PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS}
    "${TRITON_SOURCE}/include" "${CMAKE_CURRENT_BINARY_DIR}/triton/include"
    "${TRITON_SOURCE}/third_party" "${CMAKE_CURRENT_BINARY_DIR}/triton/third_party")
  target_compile_options(tma-lower PRIVATE -fno-rtti)
  target_link_libraries(tma-lower PRIVATE NVHopperTransforms TritonNvidiaGPUTransforms
    MLIRMlirOptMain MLIRTransforms MLIRControlFlowDialect MLIRUBDialect MLIRTensorDialect)
  if(APPLE)
    target_link_options(tma-lower PRIVATE -Wl,-dead_strip)
  endif()
endif()
