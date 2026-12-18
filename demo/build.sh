#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
set -euo pipefail
cd "$(dirname "$0")"
prefix=${LLVM_PREFIX:-$(llvm-config --prefix)}
cxx=${CXX:-"$prefix/bin/clang++"}
if [[ ! -f "$prefix/include/mlir/IR/MLIRContext.h" ]]; then
    echo "Set LLVM_PREFIX to an LLVM installation with MLIR headers and shared libraries." >&2
    exit 1
fi
mkdir -p build
"$cxx" -std=c++17 -I"$prefix/include" -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" \
    compiler/uniform_scale.cpp -lMLIR -lLLVM -o build/scale-opt
